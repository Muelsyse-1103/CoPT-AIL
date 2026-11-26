"""Reference update choices are local to this module; no global monkey-patching."""
from copy import deepcopy
import math

import torch
from torch.nn import functional as F

from agent.coherent import CoherentLearner
from module.coherent import gaussian_kl
from module.net import soft_update
from wrappers.fixed_bc_wrapper import module_digest
from csil_reference.models import AcmeSingleCritic


class ReferenceLearner(CoherentLearner):
    def __init__(self, reference, cfg, reward_prior='uniform'):
        super().__init__(reference, cfg, reward_prior)
        if cfg['critic_kind'] == 'acme_single':
            devices = [self.device.index or 0] if self.device.type == 'cuda' else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(cfg['seed'] + 404)
                self.critic = AcmeSingleCritic(reference.settings.obs_dim, reference.settings.action_dim,
                    cfg['critic_hidden_dim']).to(self.device)
            self.target = deepcopy(self.critic).requires_grad_(False).eval()
            self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=cfg['critic_lr'])
        self.pretrain_optimizer = torch.optim.Adam(self.critic.parameters(), lr=cfg['critic_pretrain_lr'])
        if cfg['refine_reward']:
            cls = torch.optim.SGD if cfg['reward_optimizer'] == 'sgd' else torch.optim.Adam
            self.reward_optimizer = cls(self.reward.parameters(), lr=cfg['reward_lr'])
        self.future_bound = ((-.5 * math.log(reference.settings.min_variance) + math.log(2.)) / (1 - cfg['gamma'])
                             if cfg['target_value_bound'] else None)

    def policy_penalty(self, obs, action, log_prob):
        if self.cfg['regularizer'] == 'bc_kl' and self.cfg['kl_estimator'] == 'sampled':
            return log_prob - self.reference.log_prob(obs, action)
        return self.regularization(obs, log_prob)

    def target_values(self, batch):
        with torch.no_grad():
            action, log_prob, _ = self.actor.sample(batch['next_obs'])
            value = self.q(self.target, batch['next_obs'], action) - self.beta_raw * self.policy_penalty(batch['next_obs'], action, log_prob)
            if self.future_bound is not None:
                value = value.clamp_max(self.future_bound)
            return self.reward(batch['obs'], batch['actions']) + self.cfg['gamma'] * (1 - batch['terminated']) * value

    def pretrain_step(self, batch):
        with torch.no_grad():
            # Official reference pretraining is plain SARSA, without a policy KL.
            target = self.reward(batch['obs'], batch['actions']) + self.cfg['gamma'] * (1 - batch['terminated']) * self.q(self.target, batch['next_obs'], batch['next_actions'])
        values = self.q(self.critic, batch['obs'], batch['actions'], both=True)
        bellman = sum(F.mse_loss(q, target) for q in values)
        penalty = self.gradient_penalty(batch)
        loss = bellman + self.cfg['critic_grad_penalty'] * penalty
        self.pretrain_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self._finite_step(self.critic, self.pretrain_optimizer)
        soft_update(self.critic, self.target, self.cfg['tau'])
        return dict(critic_loss=float(loss.detach()), bellman_loss=float(bellman.detach()))

    def finish_pretraining(self):
        # Online Adam is intentionally fresh, independent of the pretraining LR/moments.
        if not self.cfg['reset_critic_optimizer']:
            self.critic_optimizer.load_state_dict(self.pretrain_optimizer.state_dict())
            for group in self.critic_optimizer.param_groups:
                group['lr'] = self.cfg['critic_lr']

    def update(self, batch, expert):
        result = self._critic_step(batch, expert)
        # Reference reward SGD uses the same pre-update reward parameters as Q.
        if self.reward_optimizer is not None:
            online = batch['is_expert'].flatten() == 0
            if online.any():
                expert_value = self.reward(expert['obs'], expert['actions'])
                online_value = self.reward(batch['obs'][online], batch['actions'][online])
                regularizer = (torch.expm1(-online_value.clamp_min(-5.)) + online_value).mean()
                loss = -expert_value.mean() + self.cfg['reward_regularizer'] * regularizer
                self.reward_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self._finite_step(self.reward, self.reward_optimizer)
                result['reward_loss'] = float(loss.detach())
        self.critic.requires_grad_(False)
        try:
            action, log_prob, _ = self.actor.sample(batch['obs'])
            penalty = self.policy_penalty(batch['obs'], action, log_prob)
            loss = (self.beta_raw * penalty - self.q(self.critic, batch['obs'], action)).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self._finite_step(self.actor, self.actor_optimizer)
        finally:
            self.critic.requires_grad_(True)
        self.updates += 1
        if self.updates % self.cfg['freeze_check_every'] == 0:
            self.verify_frozen()
        result.update(actor_loss=float(loss.detach()), beta_actual=self.beta_actual,
                      policy_regularizer=float(penalty.detach().mean()))
        return result
