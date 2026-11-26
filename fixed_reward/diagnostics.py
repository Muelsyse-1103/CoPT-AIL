"""Passive PPO diagnostics: hooks observe gradients, never alter them or RNG."""
import numpy as np
import torch

from .runtime import append_json


class PPODiagnostics:
    def __init__(self, model, output):
        self.model, self.path = model, output/'diagnostics.jsonl'
        self.actor, self.critic = [], []
        self.handles, self.pending, self.gradient_rows = [], {}, []
        for name, parameter in model.policy.named_parameters():
            if 'policy_net' in name or 'action_net' in name or name == 'log_std':
                group = 'actor'
                self.actor.append(parameter)
            elif 'value_net' in name:
                group = 'critic'
                self.critic.append(parameter)
            else:
                raise ValueError(f'PPO diagnostics requires separate MLP actor/critic: {name}')
            self.handles.append(parameter.register_hook(self._gradient_hook(group)))
        self.handles.append(model.policy.optimizer.register_step_pre_hook(self._before_step))
        self.rewards, self.clipped = [], []
        self.action_stds = []

    def _gradient_hook(self, group):
        def observe(gradient):
            squared = gradient.detach().float().square().sum()
            self.pending[group] = self.pending.get(group, 0.) + squared
            # Returning None leaves the gradient exactly unchanged.
        return observe

    @staticmethod
    def _norm(parameters):
        return torch.stack([p.grad.detach().float().square().sum()
                            for p in parameters if p.grad is not None]).sum().sqrt()

    def _before_step(self, optimizer, args, kwargs):
        actor, critic = self.pending['actor'].sqrt(), self.pending['critic'].sqrt()
        total = (actor.square()+critic.square()).sqrt()
        multiplier = (self.model.max_grad_norm/(total+1e-6)).clamp(max=1.)
        self.gradient_rows.append(torch.stack([actor, critic, total, multiplier,
                                               self._norm(self.actor), self._norm(self.critic)]))
        self.pending.clear()

    def collect(self, local):
        # Values in info precede SB3's TimeLimit value bootstrap modification.
        self.rewards.extend(float(info['learned_reward']) for info in local['infos'])
        raw = np.asarray(local['actions'])
        low, high = self.model.action_space.low, self.model.action_space.high
        self.clipped.append(((raw < low) | (raw > high)).copy())
        # Reuse the distribution from the just-completed policy forward pass.
        # gSDE's exp(log_std) describes noise weights, not marginal action std.
        self.action_stds.append(self.model.policy.action_dist.distribution.scale.detach().cpu().numpy().copy())

    def flush_rollout(self, partial=False):
        if not self.rewards:
            return
        rewards = np.array(self.rewards, dtype=np.float64)
        clip = np.concatenate(self.clipped, axis=0)
        std = np.concatenate([x.reshape(-1) for x in self.action_stds])
        append_json(self.path, {'timesteps':int(self.model.num_timesteps),
            'sampling_policy_updates':int(self.model._n_updates),
            'rollout_transitions':len(rewards), 'partial_rollout':bool(partial),
            'reward_mean':float(rewards.mean()), 'reward_p05':float(np.quantile(rewards,.05)),
            'reward_p50':float(np.quantile(rewards,.5)), 'reward_p95':float(np.quantile(rewards,.95)),
            'positive_reward_fraction':float((rewards>0).mean()),
            'negative_reward_fraction':float((rewards<0).mean()),
            'zero_reward_fraction':float((rewards==0).mean()),
            'action_clipped_coordinate_fraction':float(clip.mean()),
            'action_any_clipped_fraction':float(clip.any(1).mean()),
            'action_distribution_std_mean':float(std.mean()),
            'action_distribution_std_p05':float(np.quantile(std,.05)),
            'action_distribution_std_p95':float(np.quantile(std,.95))})
        self.rewards.clear()
        self.clipped.clear()
        self.action_stds.clear()

    def flush_gradients(self):
        if not self.gradient_rows:
            return
        values = torch.stack(self.gradient_rows).cpu().numpy()
        names = ['actor_gradient_norm', 'weighted_critic_gradient_norm', 'joint_gradient_norm',
                 'joint_clip_multiplier', 'actor_gradient_norm_after_clip', 'critic_gradient_norm_after_clip']
        row = {'timesteps':int(self.model.num_timesteps), 'policy_updates':int(self.model._n_updates),
               'optimizer_minibatches':len(values)}
        row.update({name+'_mean':float(values[:,i].mean()) for i,name in enumerate(names)})
        row['joint_clip_fraction'] = float((values[:,3]<1).mean())
        row['critic_to_actor_gradient_ratio_mean'] = float(np.mean(values[:,1]/np.maximum(values[:,0],1e-12)))
        # Capture the just-finished update here, avoiding the usual CSV lag.
        for key,value in self.model.logger.name_to_value.items():
            if key.startswith('train/') and np.isscalar(value) and np.isfinite(value):
                row['ppo_'+key.split('/',1)[1]] = float(value)
        append_json(self.path, row)
        self.gradient_rows.clear()

    def close(self):
        self.flush_gradients()
        self.flush_rollout(partial=True)
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
