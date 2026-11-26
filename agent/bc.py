import os
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
import hydra

from module.critic import DoubleQCritic
from module.rot import Actor, ActorStd


class BC(object):
    def __init__(self, obs_dim, action_dim, action_range, batch_size, args):
        self.name = "bc"
        self.gamma = args.gamma
        self.batch_size = batch_size
        self.action_range = action_range
        self.device = torch.device(args.device)
        self.args = args
        agent_cfg = args.agent

        #self.actor = hydra.utils.instantiate(agent_cfg.actor_cfg).to(self.device)
        feature_dim = int(getattr(agent_cfg, 'bc_feature_dim', 50))
        hidden_dim = int(getattr(agent_cfg, 'bc_hidden_dim', 1024))
        if min(feature_dim, hidden_dim) < 1:
            raise ValueError('Native BC dimensions must be positive')
        self.actor = ActorStd(obs_dim, action_dim, feature_dim, hidden_dim,
            log_std_bounds=tuple(getattr(agent_cfg, 'log_std_bounds', (-5, 2))),
            action_distribution=getattr(agent_cfg, 'action_distribution', 'truncated'),
            std_parameterization=getattr(agent_cfg, 'std_parameterization', 'tanh'),
            fixed_std=getattr(agent_cfg, 'fixed_std', None),
            initial_std=getattr(agent_cfg, 'initial_std', None)).to(self.device)

        # optimizers
        self.actor_optimizer = Adam(self.actor.parameters(),
                                    lr=agent_cfg.actor_lr,
                                    betas=agent_cfg.actor_betas)
        self.train()

    def train(self, training=True):
        self.training = training
        self.actor.train(training)

    def choose_action(self, state, sample=False):
        state = torch.FloatTensor(state).to(self.device).unsqueeze(0)
        dist = self.actor(state)
        action = dist.sample() if sample else dist.mean
        return action.detach().cpu().numpy()[0]


    def update(self, policy_buffer, expert_buffer, logger, step):
        expert_batch = expert_buffer.get_samples(self.batch_size, self.device)
        expert_obs, _, expert_action, _, _ = expert_batch[:5]
        return self.update_batch(expert_obs, expert_action, logger, step)

    def update_batch(self, expert_obs, expert_action, logger, step):
        """Native BC update, also usable with a shuffled epoch DataLoader."""
        EPS = 1e-5
        expert_action = expert_action.clamp(-1 + EPS, 1 - EPS)
        
        losses = dict()

        loss, components = self.actor.bc_loss(
            expert_obs, expert_action,
            pre_mse_coef=getattr(self.args.agent, 'bc_pre_mse_coef', 0.1))
        nll, pre_mse = components['nll'], components['pre_mse']
        objective = getattr(self.args.agent, 'bc_objective', 'current')
        if objective == 'action_mse':
            loss = F.mse_loss(self.actor.deterministic(expert_obs), expert_action)
        elif objective != 'current':
            raise ValueError('agent.bc_objective must be current or action_mse')
        loss_scale = float(getattr(self.args.agent, 'bc_loss_scale', 1.))
        if not np.isfinite(loss_scale) or loss_scale <= 0:
            raise ValueError('agent.bc_loss_scale must be finite and positive')
        losses['actor_loss'] = loss.item()
        if hasattr(self.actor, 'std'):
            losses['actor_std'] = self.actor.std

        self.actor_optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite native BC loss')
        (loss * loss_scale).backward()
        audit_interval = int(getattr(self.args.agent, 'bc_audit_interval', 0))
        audit = audit_interval > 0 and step % audit_interval == 0
        def norm(parameters):
            return float(torch.stack([p.grad.detach().square().sum() for p in parameters if p.grad is not None]).sum().sqrt())
        if audit:
            before = [p.detach().clone() for p in self.actor.parameters()]
            for name in ('trunk', 'policy'):
                losses[f'grad_{name}_pre'] = norm(getattr(self.actor, name).parameters())
            losses['loss_backward'] = float(loss.detach() * loss_scale)
        grad_clip = getattr(self.args.agent, 'max_grad_norm', None)
        if grad_clip is not None:
            if not np.isfinite(grad_clip) or grad_clip <= 0:
                raise ValueError('agent.max_grad_norm must be finite and positive')
            losses['grad_norm'] = float(torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), float(grad_clip), error_if_nonfinite=True))
        elif audit_interval:
            losses['grad_norm'] = norm(self.actor.parameters())
        if audit:
            for name in ('trunk', 'policy'):
                losses[f'grad_{name}_post'] = norm(getattr(self.actor, name).parameters())
        self.actor_optimizer.step()
        if audit:
            losses['parameter_step_norm'] = float(torch.stack([
                (p.detach() - old).square().sum() for p, old in zip(self.actor.parameters(), before)]).sum().sqrt())
        with torch.no_grad():
            action, _, _ = self.actor.sample(expert_obs)
            mse = torch.mean((action - expert_action) ** 2)

        losses['mse'] = mse.item()
        losses['nll'] = nll.item()
        losses['pre_mse'] = pre_mse.item()
        
        if step % 100 == 0:
            logger.log_train(losses)

        return losses

    # Save model parameters
    def save(self, path, suffix=""):
        Path(path).mkdir(parents=True, exist_ok=True)
        actor_path = Path(path) / (suffix + "_bc")
        torch.save(self.actor.state_dict(), actor_path)
        Path(str(actor_path) + '.distribution.json').write_text(
            json.dumps(self.actor.distribution_settings(), indent=2), encoding='utf-8')
        Path(str(actor_path) + '.observation.json').write_text(
            json.dumps(self.actor.observation_settings(), indent=2), encoding='utf-8')
        print(f'saved actor model to {actor_path}')

    # Load model parameters
    def load(self, path, suffix=""):
        candidate = Path(path)
        actor_path = candidate if candidate.is_file() else candidate / (suffix + '_bc')
        print('Loading models from {}'.format(actor_path))
        if actor_path is not None:
            sidecar = Path(str(actor_path) + '.distribution.json')
            if sidecar.exists() and json.loads(sidecar.read_text(encoding='utf-8')) != self.actor.distribution_settings():
                raise ValueError('Actor weights require matching native distribution settings')
            observation = Path(str(actor_path) + '.observation.json')
            if observation.exists():
                settings = json.loads(observation.read_text(encoding='utf-8'))
                if settings['mode'] == 'standardized':
                    self.actor.set_observation_stats(settings['mean'], settings['std'])
                elif settings != {'mode': 'raw'} or self.actor.observation_settings()['mode'] != 'raw':
                    raise ValueError('Actor observation settings differ')
            self.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
    
    def sample_actions(self, obs, num_actions):
        """For CQL style training."""
        obs_temp = obs.unsqueeze(1).repeat(1, num_actions, 1).view(
            obs.shape[0] * num_actions, obs.shape[1])
        action, log_prob, _ = self.actor.sample(obs_temp)
        return action, log_prob.view(obs.shape[0], num_actions, 1)

    def _get_tensor_values(self, obs, actions, network=None):
        """For CQL style training."""
        action_shape = actions.shape[0]
        obs_shape = obs.shape[0]
        num_repeat = int(action_shape / obs_shape)
        obs_temp = obs.unsqueeze(1).repeat(1, num_repeat, 1).view(
            obs.shape[0] * num_repeat, obs.shape[1])
        if isinstance(network, DoubleQCritic):
            preds1, preds2 = network(obs_temp, actions, both=True)
            preds1 = preds1.view(obs.shape[0], num_repeat, 1)
            preds2 = preds2.view(obs.shape[0], num_repeat, 1)
            return preds1, preds2
        else:
            preds = network(obs_temp, actions)
            preds = preds.view(obs.shape[0], num_repeat, 1)
            return preds


