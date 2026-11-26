"""CoPT critic and SAC updates with CSIL-compatible, switchable regularization.

Critics operate in raw reward units (log density ratio / action dimension).
External returns and beta include reward.scale. This explicit change of units
keeps reward/regularizer ratios consistent without tiny optimizer gradients.
"""
from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from module.coherent import CoherentActor, CoherentReward, gaussian_kl
from module.critic import DoubleQCritic, SingleQCritic
from module.net import soft_update
from wrappers.fixed_bc_wrapper import module_digest


class CoherentLearner:
    def __init__(self, reference, cfg, reward_prior='uniform'):
        self.cfg = dict(cfg)
        self.device = next(reference.parameters()).device
        self.reference = deepcopy(reference).requires_grad_(False).eval()
        self.reference_digest = module_digest(self.reference)
        self.reference_contract = (self.reference.architecture_settings(), self.reference.observation_settings())
        if cfg['warm_start']:
            self.actor = deepcopy(reference).learn_variance().to(self.device)
        else:
            from dataclasses import replace
            settings = replace(reference.settings, fixed_std=None)
            self.actor = CoherentActor(settings).to(self.device)
            observation = reference.observation_settings()
            if observation['mode'] == 'standardized':
                self.actor.set_observation_stats(observation['mean'], observation['std'])
        self.actor.train()
        self.reward = CoherentReward(reference, reward_prior, cfg['per_action_dim'], frozen=not cfg['refine_reward']).to(self.device)
        self.initial_reward_digest = module_digest(self.reward)
        self.reward_contract = (self.reward.distribution_settings(), self.reward.scale, self.reward.observation_settings())
        cls = DoubleQCritic if cfg['double_q'] else SingleQCritic
        # The native critic consumes standardized states; the policy normalizer is frozen.
        devices = [self.device.index or 0] if self.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(cfg.get('seed', 0) + 404)
            self.critic = cls(reference.settings.obs_dim, reference.settings.action_dim,
                              cfg['critic_hidden_dim'], 2, args=None).to(self.device)
            if cfg.get('critic_layer_norm', False):
                # Retain CoPT's Linear/ReLU modules; normalize each hidden output.
                for name in ('Q1', 'Q2') if cfg['double_q'] else ('Q',):
                    original = getattr(self.critic, name)
                    modules = []
                    for index, layer in enumerate(original):
                        modules.append(layer)
                        if isinstance(layer, nn.Linear) and index < len(original) - 1:
                            modules.append(nn.LayerNorm(layer.out_features).to(self.device))
                    setattr(self.critic, name, nn.Sequential(*modules))
        self.target = deepcopy(self.critic).requires_grad_(False).eval()
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg['actor_lr'])
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=cfg['critic_lr'])
        self.reward_optimizer = (torch.optim.Adam(self.reward.parameters(), lr=cfg['reward_lr']) if cfg['refine_reward'] else None)
        self.beta_raw = cfg['beta_ratio'] * self.reward.scale
        self.beta_actual = self.beta_raw * cfg['reward_scale']
        if cfg['regularizer'] not in ('bc_kl', 'entropy'):
            raise ValueError('regularizer must be bc_kl or entropy')
        self.updates = 0

    def q(self, network, obs, actions, both=False):
        state = self.reference.transform_observation(obs)
        if isinstance(network, DoubleQCritic):
            return network(state, actions, both=both)
        value = network(state, actions)
        return (value,) if both else value

    def regularization(self, obs, sampled_log_prob=None):
        if self.cfg['regularizer'] == 'bc_kl':
            return gaussian_kl(self.actor, self.reference, obs)
        if sampled_log_prob is None:
            _, sampled_log_prob, _ = self.actor.sample(obs)
        # A uniform reference belongs in BOTH reward and Bellman regularizer.
        constant = self.reference.settings.action_dim * math.log(2.) if self.reward.prior == 'uniform' else 0.
        return sampled_log_prob + constant

    def target_values(self, batch):
        with torch.no_grad():
            action, log_prob, _ = self.actor.sample(batch['next_obs'])
            soft_value = self.q(self.target, batch['next_obs'], action) - self.beta_raw * self.regularization(batch['next_obs'], log_prob)
            return self.reward(batch['obs'], batch['actions']) + self.cfg['gamma'] * (1 - batch['terminated']) * soft_value

    def gradient_penalty(self, expert):
        action = expert['actions'].detach().requires_grad_(True)
        values = self.q(self.critic, expert['obs'], action, both=True)
        if isinstance(values, torch.Tensor):
            values = (values,)
        penalties = []
        for value in values:
            gradient, = torch.autograd.grad(value.sum(), action, create_graph=True)
            penalties.append(gradient.square().sum(-1).mean())
        return (torch.stack(penalties).mean() + 1e-12).sqrt()

    def _critic_step(self, batch, expert, pretrain=False):
        if pretrain:
            with torch.no_grad():
                following = batch['next_actions']
                if self.cfg['regularizer'] == 'bc_kl':
                    penalty = 0.
                else:
                    penalty = self.reference.log_prob(batch['next_obs'], following)
                    if self.reward.prior == 'uniform':
                        penalty = penalty + self.reference.settings.action_dim * math.log(2.)
                target = self.reward(batch['obs'], batch['actions']) + self.cfg['gamma'] * (1 - batch['terminated']) * (
                    self.q(self.target, batch['next_obs'], following) - self.beta_raw * penalty)
        else:
            target = self.target_values(batch)
        values = self.q(self.critic, batch['obs'], batch['actions'], both=True)
        if isinstance(values, torch.Tensor):
            values = (values,)
        bellman = sum(F.mse_loss(q, target) for q in values)
        penalty = self.gradient_penalty(expert) if self.cfg['critic_grad_penalty'] > 0 else bellman.new_zeros(())
        loss = bellman + self.cfg['critic_grad_penalty'] * penalty
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self._finite_step(self.critic, self.critic_optimizer)
        soft_update(self.critic, self.target, self.cfg['tau'])
        return dict(critic_loss=float(loss.detach()), bellman_loss=float(bellman.detach()),
                    critic_action_gradient=float(penalty.detach()), q_raw=float(values[0].detach().mean()),
                    target_raw=float(target.mean()))

    def _finite_step(self, model, optimizer):
        for parameter in model.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError('Nonfinite coherent gradient')
        if self.cfg.get('max_grad_norm') is not None:
            nn.utils.clip_grad_norm_(model.parameters(), self.cfg['max_grad_norm'], error_if_nonfinite=True)
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError('Nonfinite coherent parameter')

    def update(self, batch, expert):
        result = self._critic_step(batch, expert)
        # Q differentiates w.r.t. actions, but actor updates must not accumulate Q grads.
        self.critic.requires_grad_(False)
        try:
            action, log_prob, _ = self.actor.sample(batch['obs'])
            penalty = self.regularization(batch['obs'], log_prob)
            actor_loss = (self.beta_raw * penalty - self.q(self.critic, batch['obs'], action)).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self._finite_step(self.actor, self.actor_optimizer)
        finally:
            self.critic.requires_grad_(True)
        result.update(actor_loss=float(actor_loss.detach()), policy_regularizer=float(penalty.detach().mean()),
                      policy_entropy=float(-log_prob.detach().mean()), beta_actual=self.beta_actual)
        if self.reward_optimizer is not None:
            # Upstream CSIL's reward refinement regularizer. Its safety clip is
            # internal to this estimator, never a clip of the environment reward.
            expert_value = self.reward(expert['obs'], expert['actions'])
            online = batch['is_expert'].flatten() == 0
            if online.any():
                online_value = self.reward(batch['obs'][online], batch['actions'][online])
                regularizer = (torch.expm1(-online_value.clamp_min(-5.)) + online_value).mean()
                reward_loss = -expert_value.mean() + self.cfg['reward_regularizer'] * regularizer
                self.reward_optimizer.zero_grad(set_to_none=True)
                reward_loss.backward()
                self._finite_step(self.reward, self.reward_optimizer)
                result.update(reward_loss=float(reward_loss.detach()), reward_regularizer=float(regularizer.detach()))
        self.updates += 1
        if self.updates % self.cfg.get('freeze_check_every', 1000) == 0:
            self.verify_frozen()
        return result

    def verify_frozen(self):
        if (module_digest(self.reference) != self.reference_digest or
                (self.reference.architecture_settings(), self.reference.observation_settings()) != self.reference_contract):
            raise RuntimeError('BC reference changed')
        if (self.reward.distribution_settings(), self.reward.scale, self.reward.observation_settings()) != self.reward_contract:
            raise RuntimeError('Reward definition changed')
        if not self.cfg['refine_reward'] and module_digest(self.reward) != self.initial_reward_digest:
            raise RuntimeError('Frozen reward changed')

    def state_dict(self):
        return dict(actor=self.actor.state_dict(), actor_settings=self.actor.architecture_settings(),
            critic=self.critic.state_dict(), target=self.target.state_dict(), reward=self.reward.state_dict(),
            actor_optimizer=self.actor_optimizer.state_dict(), critic_optimizer=self.critic_optimizer.state_dict(),
            reward_optimizer=self.reward_optimizer.state_dict() if self.reward_optimizer else None,
            updates=self.updates, initial_reward_digest=self.initial_reward_digest,
            reference_digest=self.reference_digest, config=self.cfg)

    def load_state_dict(self, state):
        if state['config'] != self.cfg or state['actor_settings'] != self.actor.architecture_settings():
            raise ValueError('RL checkpoint configuration differs')
        if state['reference_digest'] != self.reference_digest:
            raise ValueError('RL reference mismatch')
        for name in ('actor', 'critic', 'target', 'reward', 'actor_optimizer', 'critic_optimizer'):
            getattr(self, name).load_state_dict(state[name])
        if self.reward_optimizer:
            self.reward_optimizer.load_state_dict(state['reward_optimizer'])
        self.updates = state['updates']
        self.initial_reward_digest = state['initial_reward_digest']
        self.verify_frozen()


class Replay:
    """Transition replay; TimeLimit truncation deliberately keeps bootstrapping."""
    FIELDS = ('obs', 'actions', 'next_obs', 'terminated', 'truncated')

    def __init__(self, capacity, obs_dim, action_dim, seed=0):
        self.capacity, self.size, self.position = int(capacity), 0, 0
        self.rng = np.random.default_rng(seed)
        self.arrays = {key: np.empty((capacity, obs_dim if key in ('obs', 'next_obs') else action_dim if key == 'actions' else 1), dtype=np.float32) for key in self.FIELDS}

    def add(self, obs, action, next_obs, terminated, truncated):
        for key, value in zip(self.FIELDS, (obs, action, next_obs, terminated, truncated)):
            self.arrays[key][self.position] = value
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample(self, count, device):
        if count < 1 or not self.size:
            raise ValueError('Cannot sample empty replay')
        indices = self.rng.integers(self.size, size=count)
        return {k: torch.as_tensor(v[indices], device=device) for k, v in self.arrays.items()}

    def state_dict(self):
        return dict(capacity=self.capacity, size=self.size, position=self.position,
            arrays={k: v[:self.size].copy() for k, v in self.arrays.items()}, rng=self.rng.bit_generator.state)

    def load_state_dict(self, state):
        if self.capacity != state['capacity']:
            raise ValueError('Replay capacity differs')
        self.size, self.position = state['size'], state['position']
        if not 0 <= self.size <= self.capacity or not 0 <= self.position < self.capacity:
            raise ValueError('Invalid replay metadata')
        for k, v in state['arrays'].items():
            self.arrays[k][:self.size] = v
        self.rng.bit_generator.state = state['rng']


def mixed_batch(replay, expert, batch_size, demo_fraction, rng, device):
    count = int(round(batch_size * demo_fraction))
    if not 0 <= count <= batch_size:
        raise ValueError('Invalid expert fraction')
    online_count = batch_size - count
    parts = []
    if count:
        indices = torch.as_tensor(rng.integers(len(expert['obs']), size=count), device=device)
        part = {k: expert[k][indices] for k in Replay.FIELDS}
        part['is_expert'] = torch.ones(count, 1, device=device)
        parts.append(part)
    if online_count:
        part = replay.sample(online_count, device)
        part['is_expert'] = torch.zeros(online_count, 1, device=device)
        parts.append(part)
    return {k: torch.cat([p[k] for p in parts], 0) for k in parts[0]}
