"""Native CoPT BC -> frozen ShapedStdDiscriminator -> entropy-free PPO.

Run with conf/fixed_bc.yaml. No code or checkpoints from fixed_reward/ are used.
"""
import json
import math
import platform
import random
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure as sb3_logger
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from torch.utils.data import DataLoader

from agent.bc import BC
from dataset.bc_dataset import file_digest, load_bc_dataset
from wrappers.fixed_bc_wrapper import (FixedBCRewardWrapper, assert_frozen,
    environment_spec, freeze_bc_reward, make_bc_env, module_digest, reward_transform)


FORMAT = 'copt-native-fixed-bc-v1'


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


class RunLog:
    def __init__(self, path):
        self.path = path

    def record(self, stage, **values):
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(stage=stage, **values), allow_nan=False) + '\n')

    def log_train(self, values):
        # Epoch means are logged by pretrain(), including the final partial batch.
        pass


def evaluate(cfg, action_fn, reward_model=None):
    env = make_bc_env(cfg)
    if reward_model is not None:
        env = FixedBCRewardWrapper(env, reward_model, reward_transform(cfg), float(cfg.gamma))
    returns, lengths, terminations, truncations, saturation, reward_rows = [], [], [], [], [], []
    try:
        for episode in range(int(cfg.eval.episodes)):
            obs, _ = env.reset(seed=int(cfg.eval.seed) + episode)
            total, length, saturated, components = 0., 0, 0, 0
            while True:
                action = np.clip(action_fn(obs), -1., 1.)
                saturated += int(np.count_nonzero(np.abs(action) >= .99))
                components += np.size(action)
                obs, reward, terminated, truncated, info = env.step(action)
                total += float(info['true_reward'] if reward_model is not None else reward)
                length += 1
                if terminated or truncated:
                    break
            returns.append(total)
            lengths.append(length)
            terminations.append(bool(terminated))
            truncations.append(bool(truncated))
            saturation.append(saturated / components)
            if reward_model is not None:
                reward_rows.append(info['fixed_bc_episode'])
    finally:
        env.close()
    result = {'returns': returns, 'lengths': lengths, 'mean_return': float(np.mean(returns)),
              'std_return': float(np.std(returns)), 'first_seed': int(cfg.eval.seed),
              'mean_length': float(np.mean(lengths)), 'terminated': terminations, 'truncated': truncations,
              'termination_rate': float(np.mean(terminations)), 'truncation_rate': float(np.mean(truncations)),
              'action_saturation_fractions': saturation, 'action_saturation_fraction': float(np.mean(saturation))}
    for key in ('raw_return', 'learning_return', 'discounted_raw_return', 'discounted_learning_return'):
        if reward_rows:
            result[key + 's'] = [r[key] for r in reward_rows]
            result['mean_' + key] = float(np.mean(result[key + 's']))
    return result


def fit_bc_observation(data):
    obs = data.tensors[0].double()
    return dict(mode='standardized', mean=obs.mean(0).float().tolist(),
                std=obs.std(0, correction=0).clamp_min(1e-3).float().tolist())


def new_bc(cfg, spec, observation=None):
    agent = BC(spec['obs_dim'], len(spec['action_low']), [-1., 1.], int(cfg.train.batch), cfg)
    mode = str(OmegaConf.select(cfg, 'agent.bc_observation_mode', default='raw'))
    observation = observation or {'mode': 'raw'}
    if mode not in ('raw', 'standardized') or observation['mode'] != mode:
        raise ValueError('BC observation mode/statistics mismatch')
    if mode == 'standardized':
        agent.actor.set_observation_stats(observation['mean'], observation['std'])
    return agent


def bc_checkpoint(cfg, spec, agent, record):
    return dict(format=FORMAT, actor=agent.actor.state_dict(), spec=spec,
        config=OmegaConf.to_container(cfg, resolve=True), pretraining=record,
        reward_scale=1 / len(spec['action_low']) if cfg.reward.per_action_dim else 1.,
        log_std_bounds=list(agent.actor.log_std_bounds), actor_distribution=agent.actor.distribution_settings(),
        actor_architecture=agent.actor.architecture_settings(), actor_observation=agent.actor.observation_settings())


def pretrain(cfg, spec, output, log):
    data, provenance = load_bc_dataset(hydra.utils.to_absolute_path(cfg.expert.path), spec,
        int(cfg.expert.demos), int(cfg.expert.seed), bool(cfg.expert.allow_smoke))
    observation = fit_bc_observation(data) if OmegaConf.select(cfg, 'agent.bc_observation_mode', default='raw') == 'standardized' else None
    agent = new_bc(cfg, spec, observation)
    before = module_digest(agent.actor)
    loader = DataLoader(data, batch_size=int(cfg.train.batch), shuffle=True, drop_last=False,
                        generator=torch.Generator().manual_seed(int(cfg.seed)))
    updates, processed = 0, 0
    for epoch in range(int(cfg.bc.epochs)):
        sums, samples = {}, 0
        for obs, actions in loader:
            losses = agent.update_batch(obs.to(agent.device), actions.to(agent.device), log, updates)
            if not all(math.isfinite(value) for value in losses.values()):
                raise FloatingPointError(f'Nonfinite BC loss at update {updates}')
            for key, value in losses.items():
                sums[key] = sums.get(key, 0.) + value * len(obs)
            samples += len(obs)
            updates += 1
        processed += samples
        log.record('bc', epoch=epoch + 1, updates=updates, samples=samples,
                   **{key: value / samples for key, value in sums.items()})
    agent.train(False)
    record = {'epochs': int(cfg.bc.epochs), 'updates': updates, 'samples_processed': processed,
              'actor_before': before, 'actor_after': module_digest(agent.actor),
              'provenance': provenance, 'evaluation': evaluate(cfg, agent.choose_action)}
    reward = freeze_bc_reward(agent.actor, bool(cfg.reward.per_action_dim))
    with torch.no_grad():
        obs, actions = (tensor.to(agent.device) for tensor in data.tensors)
        scores, controls = [], []
        rng = np.random.default_rng(2718)
        for start in range(0, len(obs), int(cfg.train.batch)):
            batch = obs[start:start + int(cfg.train.batch)]
            actual = actions[start:start + len(batch)]
            random_actions = torch.as_tensor(rng.uniform(-1, 1, size=actual.shape),
                                             dtype=torch.float32, device=agent.device)
            scores.extend(reward(batch, actual).flatten().cpu().tolist())
            controls.extend(reward(batch, random_actions).flatten().cpu().tolist())
    record['reward_diagnostics'] = {'demo_action_mean': float(np.mean(scores)),
        'random_action_mean': float(np.mean(controls)),
        'fraction_demo_above_random': float(np.mean(np.asarray(scores) > controls)),
        'demo_action_quantiles': np.quantile(scores, [0., .05, .5, .95, 1.]).tolist(),
        'random_action_quantiles': np.quantile(controls, [0., .05, .5, .95, 1.]).tolist()}
    record['actor_distribution'] = agent.actor.distribution_settings()
    checkpoint = bc_checkpoint(cfg, spec, agent, record)
    torch.save(checkpoint, output / 'bc.pt')
    # Raw weights require the same distribution settings, recorded alongside them.
    torch.save(agent.actor.state_dict(), output / 'actor_bc')
    write_json(output / 'actor_bc.distribution.json', checkpoint['actor_distribution'])
    write_json(output / 'actor_bc.observation.json', checkpoint['actor_observation'])
    write_json(output / 'pretraining.json', record)
    log.record('bc_evaluation', **record['evaluation'])
    return agent, checkpoint


def load_bc(cfg, spec):
    if cfg.checkpoint is None:
        raise ValueError('stage=rl requires checkpoint=/path/to/native/bc.pt')
    state = torch.load(hydra.utils.to_absolute_path(cfg.checkpoint), map_location=cfg.device, weights_only=False)
    if state.get('format') != FORMAT:
        raise ValueError('Expected a new native bc.pt; legacy fixed_reward checkpoints are retired')
    if state['spec'] != spec:
        raise ValueError('BC checkpoint environment does not match this run')
    desired_scale = 1 / len(spec['action_low']) if cfg.reward.per_action_dim else 1.
    if state['reward_scale'] != desired_scale:
        raise ValueError('Reward scale must match the BC checkpoint')
    if state['pretraining']['provenance']['quality'] == 'smoke_random' and not cfg.expert.allow_smoke:
        raise ValueError('A smoke-data checkpoint cannot be used as an expert checkpoint')
    observation = state.get('actor_observation', {'mode': 'raw'})
    agent = new_bc(cfg, spec, observation)
    if state.get('actor_architecture', agent.actor.architecture_settings()) != agent.actor.architecture_settings():
        raise ValueError('BC checkpoint architecture differs from actual configured model')
    saved_distribution = state.get('actor_distribution')
    if saved_distribution is None:
        legacy = dict(action_distribution='truncated', std_parameterization='tanh', fixed_std=None,
                      log_std_bounds=list(agent.actor.log_std_bounds))
        if agent.actor.distribution_settings() != legacy:
            raise ValueError('Legacy checkpoint uses the truncated/tanh distribution; select matching actor settings')
    elif agent.actor.distribution_settings() != saved_distribution:
        raise ValueError('BC checkpoint actor distribution settings do not match this run')
    agent.actor.load_state_dict(state['actor'], strict=True)
    if agent.actor.observation_settings() != observation:
        raise ValueError('BC checkpoint observation statistics disagree with metadata')
    agent.actor.log_std_bounds = tuple(state['log_std_bounds'])
    if module_digest(agent.actor) != state['pretraining']['actor_after']:
        raise ValueError('BC checkpoint weights do not match recorded training digest')
    agent.train(False)
    return agent, state


class Progress(BaseCallback):
    def __init__(self, cfg, output, reward, log):
        super().__init__()
        self.cfg, self.output, self.reward, self.log = cfg, output, reward, log
        self.digest, self.scale = module_digest(reward), reward.scale
        self.last_eval, self.last_save = 0, 0
        self.episodes = []

    def _on_training_start(self):
        self.last_eval = self.last_save = self.model.num_timesteps

    def _on_step(self):
        self.episodes.extend(info['fixed_bc_episode'] for info in self.locals['infos'] if 'fixed_bc_episode' in info)
        if self.num_timesteps - self.last_eval >= int(self.cfg.eval.interval):
            self.last_eval = self.num_timesteps
            assert_frozen(self.reward, self.digest, self.scale)
            result = evaluate(self.cfg, lambda obs: self.model.predict(obs, deterministic=True)[0], self.reward)
            self.log.record('ppo_evaluation', steps=self.num_timesteps, **result)
            print(f'PPO {self.num_timesteps}: return={result["mean_return"]:.3f}, length={result["mean_length"]:.1f}', flush=True)
        return True

    def _on_rollout_end(self):
        if self.episodes:
            keys = ('length', 'true_return', 'raw_return', 'learning_return', 'discounted_raw_return',
                    'discounted_learning_return', 'terminated', 'truncated', 'action_saturation_fraction')
            self.log.record('ppo_rollout', steps=self.num_timesteps, completed_episodes=len(self.episodes),
                            **{key: float(np.mean([r[key] for r in self.episodes])) for key in keys})
            self.episodes.clear()

    def _log_update(self):
        values = {key: float(value) for key, value in self.model.logger.name_to_value.items()
                  if key.startswith('train/') and np.isscalar(value) and np.isfinite(value)}
        if values:
            self.log.record('ppo_update', steps=self.num_timesteps, **values)

    def _on_training_end(self):
        self._log_update()
        self.model.logger.dump(self.num_timesteps)

    def _on_rollout_start(self):
        self._log_update()
        # Called after the preceding PPO optimization, not during a partial rollout.
        if self.num_timesteps - self.last_save >= int(self.cfg.ppo.checkpoint_interval):
            self.last_save = self.num_timesteps
            assert_frozen(self.reward, self.digest, self.scale)
            self.model.save(self.output / f'ppo_{self.num_timesteps}')


def train_ppo(cfg, spec, agent, state, output, log):
    reward = freeze_bc_reward(agent.actor, bool(cfg.reward.per_action_dim))
    digest, scale = module_digest(reward), reward.scale
    context = {'format': FORMAT, 'spec': spec, 'reward_digest': digest, 'reward_scale': scale,
               'actor_distribution': agent.actor.distribution_settings(),
               'reward_transform': asdict(reward_transform(cfg)),
               'log_std_bounds': list(reward.log_std_bounds), 'gamma': float(cfg.gamma),
               'ppo': {key: cfg.ppo[key] for key in ('n_envs', 'n_steps', 'batch_size', 'n_epochs',
                       'learning_rate', 'ent_coef', 'gae_lambda', 'clip_range')}}
    env = DummyVecEnv([lambda: Monitor(FixedBCRewardWrapper(make_bc_env(cfg), reward,
                        reward_transform(cfg), float(cfg.gamma)))
                       for _ in range(int(cfg.ppo.n_envs))])
    try:
        if cfg.resume is None:
            options = dict(context['ppo'])
            log_std_init = float(OmegaConf.select(cfg, 'ppo.log_std_init', default=0.))
            if not math.isfinite(log_std_init):
                raise ValueError('ppo.log_std_init must be finite')
            context['ppo']['log_std_init'] = log_std_init
            model = PPO('MlpPolicy', env, gamma=float(cfg.gamma), seed=int(cfg.seed), device=cfg.device,
                        verbose=0, policy_kwargs={'log_std_init': log_std_init},
                        **{key: value for key, value in options.items() if key != 'n_envs'})
            model.fixed_bc_context = context
        else:
            context['ppo']['log_std_init'] = float(OmegaConf.select(cfg, 'ppo.log_std_init', default=0.))
            model = PPO.load(hydra.utils.to_absolute_path(cfg.resume), env=env, device=cfg.device)
            saved_context = getattr(model, 'fixed_bc_context', None)
            if saved_context is not None:
                saved_context = dict(saved_context)
                saved_context.setdefault('reward_transform', {'mode': 'raw', 'offset': 0., 'constant': None})
                saved_context['reward_transform'] = dict(saved_context['reward_transform'])
                saved_context['reward_transform'].setdefault('scale', 1.)
                saved_context['ppo'] = dict(saved_context['ppo'])
                saved_context['ppo'].setdefault('log_std_init', 0.)
                if state.get('actor_distribution') is None:
                    saved_context.setdefault('actor_distribution', agent.actor.distribution_settings())
            if saved_context != context:
                raise ValueError('Resume reward/environment/PPO configuration mismatch')
            model.fixed_bc_context = context
        initial_steps = model.num_timesteps
        initial_policy = module_digest(model.policy)
        value_prefixes = ('value_net.', 'mlp_extractor.value_net.', 'vf_features_extractor.')
        initial_actor = module_digest(model.policy, exclude_prefixes=value_prefixes)
        model.set_logger(sb3_logger(str(output / 'ppo_logs'), ['csv']))
        random_rng = np.random.default_rng(int(cfg.eval.seed))
        random_result = evaluate(cfg, lambda obs: random_rng.uniform(-1, 1, len(spec['action_low'])), reward)
        bc_result = evaluate(cfg, agent.choose_action, reward)
        initial_result = evaluate(cfg, lambda obs: model.predict(obs, deterministic=True)[0], reward)
        log.record('ppo_evaluation', steps=initial_steps, **initial_result)
        # The optimizer contains only the fresh PPO policy/value network.
        reward_ids = {id(p) for p in reward.parameters()}
        assert not any(id(p) in reward_ids for group in model.policy.optimizer.param_groups for p in group['params'])
        model.learn(total_timesteps=int(cfg.ppo.steps), reset_num_timesteps=cfg.resume is None,
                    callback=Progress(cfg, output, reward, log))
        assert_frozen(reward, digest, scale)
        if not all(torch.isfinite(p).all() for p in model.policy.parameters()):
            raise FloatingPointError('Nonfinite PPO parameters')
        model.save(output / 'ppo_last')
        final_result = evaluate(cfg, lambda obs: model.predict(obs, deterministic=True)[0], reward)
        log.record('ppo_evaluation', steps=model.num_timesteps, **final_result)
        reloaded = PPO.load(output / 'ppo_last.zip', device=cfg.device)
        reload_result = evaluate(cfg, lambda obs: reloaded.predict(obs, deterministic=True)[0], reward)
        if not np.allclose(final_result['returns'], reload_result['returns'], rtol=0, atol=1e-6):
            raise RuntimeError('Policy reload changed deterministic evaluation')
        result = {'format': FORMAT, 'status': 'completed', 'initial_steps': initial_steps,
                  'requested_additional_steps': int(cfg.ppo.steps), 'actual_steps': model.num_timesteps,
                  'reward_before': digest, 'reward_after': module_digest(reward), 'reward_scale': scale,
                  'reward_frozen': True, 'entropy_coefficient': model.ent_coef,
                  'reward_transform': context['reward_transform'],
                  'policy_before': initial_policy, 'policy_after': module_digest(model.policy),
                  'actor_before': initial_actor,
                  'actor_after': module_digest(model.policy, exclude_prefixes=value_prefixes),
                  'policy_changed': initial_actor != module_digest(model.policy, exclude_prefixes=value_prefixes),
                  'bc': state['pretraining'], 'bc_evaluation': bc_result, 'random_evaluation': random_result,
                  'initial_ppo_evaluation': initial_result, 'final_ppo_evaluation': final_result,
                  'reloaded_ppo_evaluation': reload_result,
                  'resume_semantics': 'weights and optimizer restored; simulator starts new episodes'}
        write_json(output / 'result.json', result)
        return result
    finally:
        env.close()


def run(cfg):
    reward_transform(cfg)  # Reject invalid objectives before creating artifacts.
    if cfg.agent.name != 'bc':
        raise ValueError('The pretraining agent must be the native agent=bc')
    if cfg.stage not in ('all', 'pretrain', 'rl'):
        raise ValueError('stage must be all, pretrain, or rl')
    if cfg.resume is not None and cfg.stage != 'rl':
        raise ValueError('resume requires stage=rl and the original native BC checkpoint')
    if cfg.checkpoint is not None and cfg.stage != 'rl':
        raise ValueError('checkpoint is only used with stage=rl')
    if float(cfg.ppo.ent_coef) != 0.:
        raise ValueError('This experiment requires non-soft PPO: ppo.ent_coef=0')
    for value in (cfg.train.batch, cfg.bc.epochs, cfg.eval.episodes, cfg.eval.interval,
                  cfg.ppo.steps, cfg.ppo.n_envs, cfg.ppo.n_epochs, cfg.ppo.n_steps,
                  cfg.ppo.checkpoint_interval, cfg.torch_threads):
        if int(value) < 1:
            raise ValueError('Budgets, batch sizes, and intervals must be positive')
    if int(cfg.ppo.n_steps) * int(cfg.ppo.n_envs) <= 1 or int(cfg.ppo.batch_size) <= 1:
        raise ValueError('PPO rollout and batch size must exceed one')
    cfg.device = ('cuda' if torch.cuda.is_available() else 'cpu') if cfg.device == 'auto' else cfg.device
    if str(cfg.device).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA is unavailable')
    torch.set_num_threads(int(cfg.torch_threads))
    random.seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))
    probe = make_bc_env(cfg)
    try:
        spec = environment_spec(cfg, probe)
    finally:
        probe.close()
    cfg.agent.obs_dim, cfg.agent.action_dim = spec['obs_dim'], len(spec['action_low'])
    output = Path(hydra.utils.to_absolute_path(cfg.output_dir))
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'config.yaml').exists():
        raise FileExistsError(f'Use a new output_dir; existing run: {output}')
    OmegaConf.save(cfg, output / 'config.yaml', resolve=True)
    import gymnasium, stable_baselines3, mujoco
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    root = Path(__file__).resolve().parent
    sources = ('train_fixed_bc.py', 'agent/__init__.py', 'agent/bc.py', 'dataset/bc_dataset.py',
               'wrappers/fixed_bc_wrapper.py', 'module/rot.py', 'module/discriminator.py',
               'module/net.py', 'module/actor.py', 'module/critic.py', 'conf/fixed_bc.yaml',
               'conf/fixed_bc_repaired.yaml')
    for relative in sources:
        target = output / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, target)
    write_json(output / 'runtime.json', {'python': platform.python_version(), 'torch': str(torch.__version__),
        'gymnasium': gymnasium.__version__, 'stable_baselines3': stable_baselines3.__version__,
        'mujoco': mujoco.__version__, 'numpy': np.__version__,
        'source_sha256': {relative: file_digest(root / relative) for relative in sources},
        'device': str(cfg.device), 'base_revision': revision, 'local_changes': True})
    log = RunLog(output / 'metrics.jsonl')
    agent, state = pretrain(cfg, spec, output, log) if cfg.stage != 'rl' else load_bc(cfg, spec)
    if cfg.stage == 'rl':
        torch.save(state, output / 'bc.pt')  # self-contained reward + policy artifact
    if cfg.stage != 'pretrain':
        train_ppo(cfg, spec, agent, state, output, log)
    return output


@hydra.main(version_base='1.3', config_path='conf', config_name='fixed_bc')
def main(cfg):
    print(run(cfg))


if __name__ == '__main__':
    main()
