"""Opt-in, update-aligned PPO observations and BC coverage diagnostics.

No diagnostic reward, reset, gradient, optimizer or RNG changes. Raw rollout
arrays use [time, env, ...]; timeout denotes SB3's administrative truncation.
"""
from pathlib import Path

import numpy as np
import torch

from .data import file_sha256, load_demonstrations
from .envs import environment_spec
from .evaluation import actor_predictor, evaluate_policy
from .rewards import module_digest, read_pretrained
from .runtime import append_json, preserve_rng, write_json
from .training import ResearchCallback, save_bundle


def pretraining_slices(cfg, checkpoint, step):
    from .bc_variants import validation_metrics
    with preserve_rng():
        spec = environment_spec(cfg)
        payload, actor, _, transform = read_pretrained(checkpoint, spec, cfg.device)
        data = load_demonstrations(cfg.demos.path, spec, cfg.demos.count, cfg.demos.seed,
                                   cfg.demos.allow_smoke, cfg.demos.get('episode_ids'))
        n = len(data)
        samples = payload.get('sampling')
        counts = np.asarray(samples['multiplicities']) if samples else np.ones(n, dtype=int)
        train = np.asarray(samples['training_indices']) if samples else np.arange(n)
        val = np.asarray(samples['validation_indices']) if samples else np.array([], dtype=int)
        groups = {'all_selected': np.arange(n), 'prefix_0_19': np.arange(min(n, 20)),
                  'prefix_20_39': np.arange(20, min(n, 40)), 'prefix_40_59': np.arange(40, min(n, 60)),
                  'positive_sampling_probability': np.flatnonzero(counts),
                  'zero_probability_in_training_partition': train[counts[train] == 0],
                  'heldout_blocks': val}
        fits = {key: validation_metrics(actor, transform, data, ids, spec) if len(ids) else None
                for key, ids in groups.items()}
        evaluation = evaluate_policy(cfg, actor_predictor(actor, transform, spec, 'bc'), demos=data)
        report = {'step': step, 'checkpoint_sha256': file_sha256(checkpoint),
                  'eligible_unique_transitions': int(np.count_nonzero(counts)),
                  'normalization_fit_transitions': len(train), 'fits': fits,
                  'evaluation': evaluation, 'scope': 'Full-data groups are training fit, not held-out validation.'}
        target = Path(checkpoint).parent / 'coverage' / f'step_{step:08d}.json'
        write_json(target, report)
        print(f'BC update={step} return={evaluation["true_return_mean"]:.3f} '
              f'length={np.mean(evaluation["episode_lengths"]):.1f} coverage={np.count_nonzero(counts)}/{n}', flush=True)


class UpdateDiagnosticCallback(ResearchCallback):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen_updates = None
        self.cached_key, self.cached_evaluation = None, None
        self.transitions = []
        self.pending_rollout = None
        self.optimizer_steps = 0
        self.optimizer_handle = None
        self.capture_rollout = True

    def evaluate(self):
        key = (int(self.model.num_timesteps), int(self.model._n_updates))
        if key != self.cached_key:
            self.cached_evaluation = super().evaluate()
            self.cached_key = key
        return self.cached_evaluation

    def _on_training_start(self):
        if not self.cfg.rl.diagnostics.enabled or self.cfg.algo != 'ppo':
            raise ValueError('Update diagnostics require enabled PPO diagnostics.')
        if self.cfg.eval.interval <= self.cfg.rl.steps or self.cfg.rl.checkpoint_interval <= self.cfg.rl.steps:
            raise ValueError('Disable within-rollout evaluation/saving for update-aligned diagnostics.')
        self.optimizer_handle = self.model.policy.optimizer.register_step_post_hook(self._count_optimizer)
        super()._on_training_start()
        self._capture_update(force=True)

    def _count_optimizer(self, optimizer, args, kwargs):
        self.optimizer_steps += 1

    def _on_rollout_start(self):
        super()._on_rollout_start()
        self._capture_update()
        options = self.cfg.rl.diagnostics
        next_round = int(self.model._n_updates)//int(self.cfg.rl.ppo.n_epochs)+1
        first = int(options.get('save_first_rollouts', 2**60))
        interval = int(options.get('save_rollout_interval', 1))
        self.capture_rollout = next_round <= first or next_round % interval == 0

    def _on_step(self):
        if not self.capture_rollout:
            return super()._on_step()
        local = self.locals
        infos, done = local['infos'], np.asarray(local['dones'], dtype=bool)
        nxt = np.asarray(local['new_obs']).copy()
        timeout = np.asarray([info.get('TimeLimit.truncated', False) for info in infos], dtype=bool)
        for i, flag in enumerate(done):
            if flag:
                nxt[i] = infos[i]['terminal_observation']
        self.transitions.append({'next_obs': nxt, 'done': done.copy(), 'timeout': timeout,
            'environment_reward': np.asarray([i['environment_reward'] for i in infos]),
            'learned_reward': np.asarray([i['learned_reward'] for i in infos]),
            'executed_actions': np.asarray(local['clipped_actions']).copy()})
        return super()._on_step()

    def _on_rollout_end(self):
        super()._on_rollout_end()
        if not self.capture_rollout:
            return
        buffer = self.model.rollout_buffer
        if not buffer.full or len(self.transitions) != buffer.buffer_size:
            raise ValueError('Diagnostic buffer must contain exactly one complete rollout.')
        data = {key: np.stack([r[key] for r in self.transitions]) for key in self.transitions[0]}
        for name in ('observations', 'actions', 'rewards', 'episode_starts', 'values', 'log_probs', 'advantages', 'returns'):
            data[name] = np.asarray(getattr(buffer, name)).copy()
        data['terminated_effective'] = data['done'] & ~data['timeout']
        data['last_values'] = self.locals['values'].detach().cpu().numpy().reshape(-1)
        data['last_dones'] = np.asarray(self.locals['dones']).copy()
        # Store the same float32 recurrence used by the replay audit.  SB3's
        # in-place buffer recurrence and a NumPy audit can differ by a few ulps
        # for large negative learned rewards; the diagnostic artifact should
        # be self-consistent without changing the training buffer.
        gae = np.zeros(data['rewards'].shape[1], dtype=np.float32)
        audited = np.empty_like(data['advantages'])
        gamma, lam = float(self.model.gamma), float(self.model.gae_lambda)
        for i in reversed(range(data['rewards'].shape[0])):
            next_live = 1. - (data['last_dones'] if i == data['rewards'].shape[0] - 1
                              else data['episode_starts'][i + 1])
            next_value = data['last_values'] if i == data['rewards'].shape[0] - 1 else data['values'][i + 1]
            delta = data['rewards'][i] + gamma * next_value * next_live - data['values'][i]
            gae = delta + gamma * lam * next_live * gae
            audited[i] = gae
        data['advantages'] = audited
        data['returns'] = audited + data['values']
        if not all(np.isfinite(a).all() for a in data.values()):
            raise ValueError('Nonfinite diagnostic rollout.')
        folder = self.output / 'rollouts'
        folder.mkdir(exist_ok=True)
        path = folder / f'step_{self.model.num_timesteps:08d}.npz'
        np.savez_compressed(path, **data)
        self.pending_rollout = (path, data)
        self.transitions.clear()

    def _capture_update(self, force=False):
        update = int(self.model._n_updates)
        if update == self.seen_updates:
            return
        options = self.cfg.rl.diagnostics
        rounds = update//int(self.cfg.rl.ppo.n_epochs)
        if (not force and rounds > int(options.get('evaluate_first_updates', 2**60))
                and rounds % int(options.get('evaluate_update_interval', 1)) != 0):
            self.pending_rollout = None
            return
        self.reward.assert_frozen()
        evaluation = self.evaluate()
        prefix = self.output / f'update_{update:04d}'
        save_bundle(self.model, prefix, self.signature, self.reward)
        record = {'timesteps': int(self.model.num_timesteps), 'ppo_epochs': update,
                  'rollout_updates_total': update // int(self.cfg.rl.ppo.n_epochs),
                  'optimizer_steps_this_attempt': self.optimizer_steps,
                  'policy_digest': module_digest(self.model.policy),
                  'policy_sha256': file_sha256(prefix.with_suffix('.zip')),
                  'true_return': evaluation['true_return_mean'],
                  'episode_length': float(np.mean(evaluation['episode_lengths'])),
                  'discounted_reward': evaluation['discounted_learned_return_mean'],
                  'resumed_attempt': bool(self.cfg.rl.resume)}
        if self.pending_rollout:
            path, data = self.pending_rollout
            obs = data['observations'].reshape(-1, *self.model.observation_space.shape)
            actions = data['actions'].reshape(-1, *self.model.action_space.shape)
            new_lp = []
            with preserve_rng(), torch.no_grad():
                for start in range(0, len(obs), 1024):
                    x = torch.as_tensor(obs[start:start+1024], device=self.model.device)
                    a = torch.as_tensor(actions[start:start+1024], device=self.model.device)
                    new_lp.extend(self.model.policy.evaluate_actions(x, a)[1].cpu().numpy())
            delta = np.asarray(new_lp) - data['log_probs'].reshape(-1)
            record.update(rollout_file=str(path.relative_to(self.output)), rollout_sha256=file_sha256(path),
                sampled_reward_mean=float(data['learned_reward'].mean()),
                sampled_true_reward_mean=float(data['environment_reward'].mean()),
                ended_transition_fraction=float(data['done'].mean()),
                terminal_transition_fraction=float(data['terminated_effective'].mean()),
                timeout_transition_fraction=float(data['timeout'].mean()),
                positive_raw_gae_fraction=float((data['advantages'] > 0).mean()),
                post_update_logprob_delta_mean=float(delta.mean()),
                positive_gae_logprob_delta_mean=float(delta[data['advantages'].reshape(-1) > 0].mean())
                    if (data['advantages'] > 0).any() else None)
            self.pending_rollout = None
        append_json(self.output / 'update_trace.jsonl', record)
        self.seen_updates = update
        print(f'PPO rollout_update={record["rollout_updates_total"]} steps={record["timesteps"]} '
              f'return={record["true_return"]:.3f} length={record["episode_length"]:.1f}', flush=True)

    def _on_training_end(self):
        try:
            super()._on_training_end()
            self._capture_update(force=True)
        finally:
            if self.optimizer_handle is not None:
                self.optimizer_handle.remove()
