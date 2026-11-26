"""Explicit reward ablations and an opt-in, first-rollout critic warm start."""
import hashlib
import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from .rewards import FixedReward
from .runtime import preserve_rng, write_json


class BCObjectiveReward(FixedReward):
    def __init__(self, base, transform, scale, constant=None):
        if transform not in ('logratio', 'softplus', 'constant'):
            raise ValueError('Unknown BC reward objective.')
        if transform == 'constant' and (constant is None or not math.isfinite(constant) or constant <= 0):
            raise ValueError('Constant control needs a fixed positive calibration value.')
        super().__init__(base.spec, scale=scale, transform=transform, constant=constant,
                         base_semantics=base.export_metadata(),
                         boundary='zero_absorbing_tail; transformed objectives change termination preference')
        self.base = base
        self.transform_name, self.constant = transform, constant
        self.seal()

    def transform_value(self, x):
        if self.transform_name == 'softplus':
            return F.softplus(x)
        if self.transform_name == 'constant':
            return torch.full_like(x, self.constant)
        return x

    def raw_reward(self, obs, action, next_obs, terminated, env_reward):
        return self.transform_value(self.base.raw_reward(obs, action, next_obs, terminated, env_reward))

    @torch.no_grad()
    def diagnostics(self, obs, action):
        values = self.base.diagnostics(obs, action)
        values['training_reward'] = self.transform_value(values['relative_reward_unscaled'])*self.scale
        return values

    def export_metadata(self):
        return json.loads(bytes(self.semantics.cpu().tolist()).decode())

    def runtime_settings(self):
        return json.dumps({'base': super().runtime_settings(), 'transform': self.transform_name,
                           'constant': self.constant, 'inner': self.base.runtime_settings()}, sort_keys=True)


def actor_digest(policy):
    digest = hashlib.sha256()
    for name, tensor in sorted(policy.state_dict().items()):
        if 'policy_net' in name or 'action_net' in name or name == 'log_std':
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def complete_episode_targets(buffer, transitions, gamma):
    """MC targets only for reset-to-true-terminal episodes, excluding timeouts."""
    ids = np.full(buffer.rewards.shape, -1, dtype=np.int64)
    targets = np.zeros_like(buffer.rewards)
    rewards = np.stack([t['learned_reward'] for t in transitions])
    done = np.stack([t['done'] for t in transitions])
    timeout = np.stack([t['timeout'] for t in transitions])
    count = 0
    for env in range(buffer.n_envs):
        start = None
        for t in range(buffer.buffer_size):
            if buffer.episode_starts[t, env]:
                start = t
            if done[t, env]:
                if start is not None and not timeout[t, env]:
                    total = 0.
                    for k in reversed(range(start, t+1)):
                        total = float(rewards[k, env])+gamma*total
                        targets[k, env], ids[k, env] = total, count
                    count += 1
                start = None
    return targets, ids, count


def warm_start_critic(model, transitions, options, output):
    """Separate value optimizer; restore RNG and leave actor bit-identical."""
    buffer = model.rollout_buffer
    targets, ids, count = complete_episode_targets(buffer, transitions, model.gamma)
    before = actor_digest(model.policy)
    report = {'complete_episodes': count, 'actor_before': before, 'optimizer_steps': 0,
              'scope': 'First-rollout MC value warm start; episode holdout; actor/entropy/BC unchanged.'}
    if count < int(options.get('min_episodes', 10)):
        report.update(status='skipped_insufficient_complete_episodes', actor_after=before)
        write_json(output/'critic_warmup.json', report)
        model._critic_warmup_done = True
        return
    obs = buffer.observations.reshape(-1, *model.observation_space.shape)
    generator = np.random.default_rng(int(options.get('seed', 7301)))
    shuffled = generator.permutation(count)
    val_count = max(1, min(count-1, int(math.ceil(count*.2))))
    val_mask = np.isin(ids.ravel(), shuffled[:val_count])
    train_ids = np.flatnonzero((ids.ravel() >= 0) & ~val_mask)
    val_ids = np.flatnonzero(val_mask)
    named = list(model.policy.named_parameters())
    critic = [p for name, p in named if 'value_net' in name]
    if not critic or any(not ('value_net' in name or 'policy_net' in name or 'action_net' in name or name == 'log_std') for name, _ in named):
        raise ValueError('Warm start requires separate MLP actor and critic.')
    pre_values, pre_advantages = buffer.values.copy(), buffer.advantages.copy()
    x = torch.as_tensor(obs, dtype=torch.float32, device=model.device)
    y = torch.as_tensor(targets.ravel(), device=model.device)
    val_index = torch.as_tensor(val_ids, device=model.device)
    best = [p.detach().clone() for p in critic]
    mode = model.policy.training
    with preserve_rng():
        model.policy.set_training_mode(True)
        optimizer = torch.optim.Adam(critic, lr=float(options.get('learning_rate', 3e-4)))
        def mse():
            with torch.no_grad():
                predictions = torch.cat([model.policy.predict_values(x[val_index[k:k+1024]]).ravel()
                                         for k in range(0, len(val_ids), 1024)])
                return float(F.mse_loss(predictions, y[val_index]).item())
        initial = best_loss = mse()
        history = [{'step': 0, 'validation_mse': initial}]
        for step in range(1, int(options.get('steps', 800))+1):
            batch = generator.choice(train_ids, size=min(int(options.get('batch_size', 512)), len(train_ids)), replace=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model.policy.predict_values(x[batch]).ravel(), y[batch])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite critic warm-start loss.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic, model.max_grad_norm)
            optimizer.step()
            report['optimizer_steps'] = step
            if step % 50 == 0 or step == int(options.get('steps', 800)):
                measured = mse()
                history.append({'step': step, 'validation_mse': measured})
                if measured < best_loss:
                    best_loss, best = measured, [p.detach().clone() for p in critic]
                if (output/'STOP').exists():
                    break
        with torch.no_grad():
            for parameter, value in zip(critic, best):
                parameter.copy_(value)
            values = torch.cat([model.policy.predict_values(x[k:k+1024]).ravel() for k in range(0, len(x), 1024)])
            buffer.values[:] = values.cpu().numpy().reshape(buffer.values.shape)
            learned = np.stack([t['learned_reward'] for t in transitions])
            timeouts = np.stack([t['timeout'] for t in transitions])
            buffer.rewards[:] = learned
            if timeouts.any():
                nxt = np.stack([t['next_obs'] for t in transitions])[timeouts]
                value = model.policy.predict_values(torch.as_tensor(nxt, dtype=torch.float32, device=model.device))
                buffer.rewards[timeouts] += model.gamma*value.cpu().numpy().ravel()
            last_values = model.policy.predict_values(torch.as_tensor(model._last_obs, dtype=torch.float32, device=model.device)).ravel()
        buffer.compute_returns_and_advantage(last_values, np.asarray(transitions[-1]['done']))
        model.policy.set_training_mode(mode)
        model.policy.optimizer.zero_grad(set_to_none=True)
    after = actor_digest(model.policy)
    if before != after:
        raise RuntimeError('Critic warm start modified actor parameters.')
    report.update(status='completed', actor_after=after, initial_validation_mse=initial,
                  best_validation_mse=best_loss, zero_baseline_mse=float(np.mean(targets.ravel()[val_ids]**2)),
                  constant_baseline_mse=float(np.mean((targets.ravel()[val_ids]-targets.ravel()[train_ids].mean())**2)),
                  training_episodes=count-val_count, validation_episodes=val_count,
                  training_transitions=len(train_ids), validation_transitions=len(val_ids), history=history)
    np.savez_compressed(output/'critic_warmup_data.npz', observations=buffer.observations,
                        targets=targets, episode_ids=ids, validation_episode_ids=shuffled[:val_count],
                        pre_values=pre_values, pre_advantages=pre_advantages,
                        fitted_values=buffer.values, recomputed_advantages=buffer.advantages,
                        last_values=last_values.cpu().numpy())
    write_json(output/'critic_warmup.json', report)
    model._critic_warmup_done = True
    print(f'CRITIC warmup steps={report["optimizer_steps"]} validation_MSE={initial:.6g}->{best_loss:.6g} actor_unchanged=True', flush=True)


def recovery_callback():
    from .update_diagnostic import UpdateDiagnosticCallback
    class RecoveryCallback(UpdateDiagnosticCallback):
        def _on_rollout_end(self):
            options = self.cfg.rl.get('critic_warmup', {})
            if options.get('enabled', False) and not getattr(self.model, '_critic_warmup_done', False):
                warm_start_critic(self.model, self.transitions, options, self.output)
                if self.diagnostics:
                    self.diagnostics.pending.clear()
                with torch.no_grad():
                    self.locals['values'] = self.model.policy.predict_values(
                        torch.as_tensor(self.model._last_obs, dtype=torch.float32, device=self.model.device))
            super()._on_rollout_end()
    return RecoveryCallback
