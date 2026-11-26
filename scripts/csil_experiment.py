"""Reproducible BC / fixed-reward soft-RL engine for CSIL component ablations.

Only observations/actions and environment boundaries enter training. Environment
rewards and holdout demonstrations are diagnostic, never checkpoint selectors.
"""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent.coherent import CoherentLearner, Replay, mixed_batch
from dataset.bc_dataset import file_digest, load_bc_dataset
from module.coherent import CoherentActor, CoherentReward, DensityConfig, actor_from_settings, gaussian_kl
from train_fixed_bc import fit_bc_observation
from wrappers.fixed_bc_wrapper import assert_frozen, environment_spec, make_bc_env, module_digest

FORMAT = 'copt-csil-bc-v2'
LEGACY_FORMAT = 'copt-csil-bc-v1'
UPSTREAM = 'https://github.com/google-deepmind/csil/tree/f23a89b67e5a81e5de54da04155870bdb6e87560'
SOURCES = ['module/coherent.py', 'agent/coherent.py', 'scripts/csil_experiment.py',
    'scripts/run_csil_ablation.py', 'train_fixed_csil.py', 'conf/fixed_csil.yaml',
    'module/rot.py', 'module/critic.py', 'module/net.py', 'dataset/bc_dataset.py',
    'wrappers/fixed_bc_wrapper.py', 'train_fixed_bc.py', 'conf/fixed_bc.yaml',
    'conf/fixed_bc_repaired.yaml', 'conf/agent/bc.yaml', 'conf/env/hopper.yaml',
    'scripts/evaluate_bc_reward_correlation.py', 'scripts/evaluate_bc_reward_generalization.py',
    'scripts/evaluate_bc_true_reward.py', 'scripts/bc_reward_source_diagnostics.py']


def json_write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def torch_write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def event(directory, stage, **values):
    row = dict(stage=stage, **values)
    with (Path(directory) / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, allow_nan=False) + '\n')
    print(json.dumps(row, allow_nan=False), flush=True)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda']])


@contextmanager
def preserved_rng():
    state = rng_state()
    try:
        yield
    finally:
        restore_rng(state)


def configuration(overrides=()):
    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        return compose(config_name='fixed_csil', overrides=list(overrides))


def validate_config(cfg):
    positive = [cfg.train.batch, cfg.expert.demos, cfg.bc.updates, cfg.bc.entropy_patience,
        cfg.bc.log_every, cfg.bc.checkpoint_every, cfg.eval.episodes, cfg.eval.interval,
        cfg.rl.steps, cfg.rl.batch_size, cfg.rl.replay_capacity, cfg.rl.updates_per_step,
        cfg.rl.log_every, cfg.rl.checkpoint_every, cfg.rl.freeze_check_every, cfg.rl.critic_hidden_dim]
    if any(int(v) != v or v < 1 for v in positive):
        raise ValueError('Budgets, dimensions and intervals must be positive integers')
    if not cfg.bc.snapshots or len(set(cfg.bc.snapshots)) != len(cfg.bc.snapshots) or min(cfg.bc.snapshots) < 1 or max(cfg.bc.snapshots) > cfg.bc.updates:
        raise ValueError('BC snapshots must be unique positive budgets <= bc.updates')
    if cfg.bc.objective not in ('current', 'action_mse', 'faithful', 'calibrate'):
        raise ValueError('Invalid BC objective')
    if cfg.agent.bc_observation_mode != 'standardized':
        raise ValueError('This controlled batch retains standardized observations')
    if cfg.reward.mode != 'raw' or cfg.reward.offset != 0 or cfg.reward.constant is not None:
        raise ValueError('CSIL branch requires an explicit raw reward transform')
    if cfg.reward.prior not in ('uniform', 'none') or not math.isfinite(cfg.reward.scale) or cfg.reward.scale <= 0:
        raise ValueError('Invalid reward definition')
    if not 0 <= cfg.rl.demo_fraction <= 1 or not 0 <= cfg.rl.tau <= 1 or not 0 <= cfg.gamma < 1:
        raise ValueError('Invalid replay fraction, target tau or discount')
    if cfg.rl.learn_after < 0 or cfg.rl.critic_pretrain < 0 or cfg.bc.min_updates < 0:
        raise ValueError('Warmup and minimum updates must be nonnegative')
    for value in [cfg.agent.actor_lr, cfg.rl.actor_lr, cfg.rl.critic_lr, cfg.rl.reward_lr]:
        if not math.isfinite(value) or value <= 0:
            raise ValueError('Learning rates must be positive and finite')
    for value in [cfg.rl.beta_ratio, cfg.rl.critic_grad_penalty, cfg.rl.reward_regularizer]:
        if not math.isfinite(value) or value < 0:
            raise ValueError('Regularizer coefficients must be nonnegative and finite')
    if cfg.rl.regularizer not in ('bc_kl', 'entropy'):
        raise ValueError('Unknown RL regularizer')
    if cfg.bc.entropy_floor is not None and not math.isfinite(cfg.bc.entropy_floor):
        raise ValueError('Invalid entropy floor')
    for value in (cfg.agent.max_grad_norm, cfg.rl.max_grad_norm):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError('Invalid gradient clipping threshold')
    if not 0 <= cfg.seed < 2**32:
        raise ValueError('Seed must be uint32')


def read_transitions(path, spec, count, seed, allow_smoke, device):
    dataset, provenance = load_bc_dataset(path, spec, count, seed, allow_smoke)
    with np.load(path, allow_pickle=False) as z:
        ids = z['episode_id']
        indices = np.concatenate([np.flatnonzero(ids == ep) for ep in provenance['episode_ids']])
        next_obs = z['next_obs'][indices].astype(np.float32)
        terminated, truncated = (z[k][indices].astype(np.float32) for k in ('terminated', 'truncated'))
        metadata = json.loads(str(z['metadata_json'].item()))
    obs, actions = [v.to(device) for v in dataset.tensors]
    next_actions = torch.zeros_like(actions)
    known = np.zeros(len(indices), dtype=bool)
    for offset in range(len(indices) - 1):
        if ids[indices[offset]] == ids[indices[offset + 1]]:
            next_actions[offset] = actions[offset + 1]
            known[offset] = True
    tensors = dict(obs=obs, actions=actions, next_obs=torch.as_tensor(next_obs, device=device),
        terminated=torch.as_tensor(terminated, device=device), truncated=torch.as_tensor(truncated, device=device),
        next_actions=next_actions, next_action_known=torch.as_tensor(known, device=device))
    return dict(dataset=dataset, tensors=tensors, provenance=provenance, metadata=metadata)


def prepare(cfg):
    validate_config(cfg)
    cfg = deepcopy(cfg)
    cfg.device = ('cuda' if torch.cuda.is_available() else 'cpu') if cfg.device == 'auto' else cfg.device
    if cfg.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    torch.set_num_threads(int(cfg.torch_threads))
    env = make_bc_env(cfg)
    try:
        spec = environment_spec(cfg, env)
    finally:
        env.close()
    cfg.agent.obs_dim, cfg.agent.action_dim = spec['obs_dim'], len(spec['action_low'])
    train = read_transitions(Path(cfg.expert.path), spec, int(cfg.expert.demos), int(cfg.expert.seed), bool(cfg.expert.allow_smoke), cfg.device)
    holdout = None
    if cfg.holdout:
        with np.load(cfg.holdout, allow_pickle=False) as z:
            count = len(np.unique(z['episode_id']))
        holdout = read_transitions(Path(cfg.holdout), spec, count, 0, bool(cfg.expert.allow_smoke), cfg.device)
        if train['metadata'].get('source_dataset') != holdout['metadata'].get('source_dataset'):
            raise ValueError('Training/holdout source mismatch')
        if set(train['provenance']['episode_ids']) & set(holdout['provenance']['episode_ids']):
            raise ValueError('Training/holdout episode overlap')
    observation = fit_bc_observation(train['dataset'])
    settings = DensityConfig(spec['obs_dim'], len(spec['action_low']),
        architecture=cfg.csil.architecture, feature_dim=int(cfg.agent.bc_feature_dim), hidden_dim=int(cfg.agent.bc_hidden_dim),
        hidden_sizes=tuple(cfg.csil.hidden_sizes), bottleneck=int(cfg.csil.bottleneck), stationary_features=int(cfg.csil.stationary_features),
        activation=cfg.csil.activation, triangle_version=cfg.csil.triangle_version,
        prior_variance=float(cfg.csil.prior_variance), min_variance=float(cfg.csil.min_variance),
        fixed_std=cfg.csil.fixed_std, initial_std=float(cfg.csil.initial_std), log_std_bounds=tuple(cfg.agent.log_std_bounds))
    if cfg.bc.objective in ('faithful', 'calibrate') and settings.fixed_std is not None:
        raise ValueError('Faithful/calibration objectives require learned variance')
    if cfg.bc.objective == 'calibrate' and not cfg.bc.calibrate_from:
        raise ValueError('Calibration requires bc.calibrate_from')
    protocol_cfg = OmegaConf.to_container(cfg, resolve=True)
    protocol_cfg.pop('output_dir', None)
    protocol_cfg.pop('resume', None)
    protocol_cfg.pop('checkpoint', None)
    import gymnasium, mujoco
    protocol = dict(format='copt-csil-experiment-v1', config=protocol_cfg, spec=spec,
        architecture=asdict(settings), observation=observation,
        train=train['provenance'], holdout=holdout['provenance'] if holdout else None,
        sources={p: file_digest(ROOT / p) for p in SOURCES}, upstream=UPSTREAM,
        runtime=dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                     gymnasium=gymnasium.__version__, mujoco=mujoco.__version__, device=cfg.device, threads=cfg.torch_threads))
    if cfg.bc.calibrate_from:
        protocol['calibration_checkpoint_sha256'] = file_digest(cfg.bc.calibrate_from)
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    return cfg, spec, train, holdout, observation, settings, dict(protocol=protocol, signature=signature)


class ShuffledBatches:
    def __init__(self, length, batch_size, seed):
        self.length, self.batch_size = length, batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.order, self.position = torch.randperm(length, generator=self.generator), 0

    def next(self):
        if self.position == self.length:
            self.order = torch.randperm(self.length, generator=self.generator)
            self.position = 0
        batch = self.order[self.position:self.position + self.batch_size]
        self.position += len(batch)
        return batch

    def state_dict(self):
        return dict(order=self.order, position=self.position, generator=self.generator.get_state())

    def load_state_dict(self, state):
        self.order, self.position = state['order'].cpu(), state['position']
        self.generator.set_state(state['generator'].cpu())


def subset(tensors, indices):
    return {k: v[indices.to(v.device)] for k, v in tensors.items()}


@torch.no_grad()
def density_metrics(actor, data, seed=91, batch_size=1024):
    rng = torch.Generator().manual_seed(seed)
    totals = dict(mse=0., nll=0., entropy=0., std=0., saturated=0., demo_above_random=0.)
    count = len(data['obs'])
    for start in range(0, count, batch_size):
        obs, actions = data['obs'][start:start + batch_size], data['actions'][start:start + batch_size]
        mean, log_std = actor.params(obs)
        noise = torch.randn(mean.shape, generator=rng).to(mean.device)
        _, log_probability, _ = actor.sample(obs, noise)
        random_actions = 2 * torch.rand(actions.shape, generator=rng).to(actions.device) - 1
        values = dict(mse=(mean.tanh() - actions).square().mean(), nll=-actor.log_prob(obs, actions).mean(),
            entropy=-log_probability.mean(), std=log_std.exp().mean(), saturated=(mean.tanh().abs() >= .99).float().mean(),
            demo_above_random=(actor.log_prob(obs, actions) > actor.log_prob(obs, random_actions)).float().mean())
        for k, v in values.items():
            totals[k] += len(obs) * float(v)
    result = {k: v / count for k, v in totals.items()}
    result['rmse'] = math.sqrt(result['mse'])
    if not all(math.isfinite(v) for v in result.values()):
        raise FloatingPointError('Nonfinite density diagnostics')
    return result


@torch.no_grad()
def evaluate(cfg, actor, reward, stochastic=False):
    env = make_bc_env(cfg)
    device = next(actor.parameters()).device
    noise_rng = torch.Generator().manual_seed(int(cfg.eval.seed) + 2027)
    rows = []
    try:
        for ep in range(int(cfg.eval.episodes)):
            obs, _ = env.reset(seed=int(cfg.eval.seed) + ep)
            total, learned, discounted, length = 0., 0., 0., 0
            while True:
                tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)[None]
                if stochastic:
                    noise = torch.randn((1, actor.settings.action_dim), generator=noise_rng).to(device)
                    action = actor.sample(tensor, noise)[0][0].cpu().numpy()
                else:
                    action = actor.deterministic(tensor)[0].cpu().numpy()
                value = float(reward(tensor, torch.as_tensor(action, device=device)[None]).item()) * cfg.reward.scale
                obs, true_reward, term, trunc, _ = env.step(action)
                total += float(true_reward)
                learned += value
                discounted += cfg.gamma ** length * value
                length += 1
                if term or trunc:
                    break
            rows.append(dict(true_return=total, learning_return=learned, discounted_learning_return=discounted,
                             length=length, terminated=bool(term), truncated=bool(trunc)))
    finally:
        env.close()
    return dict(episodes=rows, mean_return=float(np.mean([r['true_return'] for r in rows])),
                mean_length=float(np.mean([r['length'] for r in rows])),
                early30_fraction=float(np.mean([r['length'] <= 30 for r in rows])), stochastic_policy=stochastic)


def contract(state):
    return {k: state[k] for k in ('format', 'spec', 'actor_architecture', 'actor_observation',
                                 'actor_distribution', 'reward_scale', 'reward_prior', 'pretraining')}


def export_checkpoint(actor, cfg, spec, provenance, updates, budget, diagnostics=None):
    state = dict(format=FORMAT, actor=actor.state_dict(), config=OmegaConf.to_container(cfg, resolve=True), spec=spec,
        actor_architecture=actor.architecture_settings(), actor_observation=actor.observation_settings(),
        actor_distribution=actor.distribution_settings(), reward_scale=1 / actor.settings.action_dim if cfg.reward.per_action_dim else 1.,
        reward_prior=cfg.reward.prior, pretraining=dict(updates=updates, requested_updates=budget,
            provenance=provenance, actor_after=module_digest(actor), diagnostics=diagnostics or {}))
    state['contract_sha256'] = hashlib.sha256(json.dumps(contract(state), sort_keys=True).encode()).hexdigest()
    return state


def load_checkpoint(path, device='cpu'):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('format') not in (FORMAT, LEGACY_FORMAT):
        raise ValueError('Expected a CSIL component BC checkpoint')
    expected = hashlib.sha256(json.dumps(contract(state), sort_keys=True).encode()).hexdigest()
    if state.get('contract_sha256') != expected:
        raise ValueError('Coherent checkpoint metadata changed')
    if state['format'] == FORMAT and 'triangle_version' not in state['actor_architecture']:
        raise ValueError('New coherent checkpoint requires an explicit triangle version')
    if state['format'] == LEGACY_FORMAT and 'triangle_version' in state['actor_architecture']:
        raise ValueError('Legacy coherent checkpoint cannot declare a new triangle version')
    actor = actor_from_settings(state['actor_architecture'], state['actor_observation'], state['actor'], device).eval()
    if actor.distribution_settings() != state['actor_distribution'] or module_digest(actor) != state['pretraining']['actor_after']:
        raise ValueError('Coherent checkpoint distribution/digest mismatch')
    cfg = OmegaConf.create(state['config'])
    if cfg.reward.prior != state['reward_prior'] or (1 / actor.settings.action_dim if cfg.reward.per_action_dim else 1.) != state['reward_scale']:
        raise ValueError('Coherent checkpoint reward definition mismatch')
    reward = CoherentReward(actor, state['reward_prior'], bool(cfg.reward.per_action_dim)).to(device)
    return state, actor, reward


def import_native_checkpoint(path, device):
    from train_fixed_bc import load_bc, FORMAT as NATIVE_FORMAT
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('format') in (FORMAT, LEGACY_FORMAT):
        state, actor, _ = load_checkpoint(path, device)
        return state, actor
    if state.get('format') != NATIVE_FORMAT:
        raise ValueError('Unsupported calibration checkpoint')
    cfg = OmegaConf.create(state['config'])
    cfg.checkpoint, cfg.device = str(Path(path).resolve()), device
    native, state = load_bc(cfg, state['spec'])
    dist, arch = native.actor.distribution_settings(), native.actor.architecture_settings()
    if dist['action_distribution'] != 'squashed' or dist['std_parameterization'] != 'clamp':
        raise ValueError('Only repaired squashed/clamp native checkpoints can be imported')
    actor = CoherentActor(DensityConfig(arch['obs_dim'], arch['action_dim'], architecture='native',
        feature_dim=arch['feature_dim'], hidden_dim=arch['hidden_dim'], fixed_std=dist['fixed_std'],
        log_std_bounds=tuple(dist['log_std_bounds']))).to(device)
    actor.model.load_state_dict({k: v for k, v in native.actor.state_dict().items() if not k.startswith('observation_')}, strict=True)
    observation = native.actor.observation_settings()
    if observation['mode'] == 'standardized':
        actor.set_observation_stats(observation['mean'], observation['std'])
    return state, actor


def train_bc(prepared, directory, resume=False, stop_after=None):
    cfg, spec, train, holdout, observation, settings, plan = prepared
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    seed_all(int(cfg.seed))
    actor = actor_from_settings(asdict(settings), observation, device=cfg.device)
    if cfg.bc.objective == 'calibrate':
        state, actor = import_native_checkpoint(cfg.bc.calibrate_from, cfg.device)
        if state['spec'] != spec or state['pretraining']['provenance']['sha256'] != train['provenance']['sha256'] or set(state['pretraining']['provenance']['episode_ids']) != set(train['provenance']['episode_ids']):
            raise ValueError('Calibration checkpoint uses different training data/spec')
        actor.learn_variance(calibrate_only=True)
    optimizer = torch.optim.Adam(actor.parameters(), lr=float(cfg.agent.actor_lr), betas=tuple(cfg.agent.actor_betas))
    sampler = ShuffledBatches(len(train['dataset']), int(cfg.train.batch), int(cfg.seed))
    step, bad_entropy, stopped, rows = 0, 0, False, []
    last = directory / 'last.pt'
    if last.exists():
        if not resume:
            raise FileExistsError('BC output exists; use resume')
        saved = torch.load(last, map_location=cfg.device, weights_only=False)
        if saved['signature'] != plan['signature']:
            raise ValueError('BC resume source/config/data mismatch')
        actor.load_state_dict(saved['actor'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler'])
        step, bad_entropy, stopped, rows = saved['step'], saved['bad_entropy'], saved['stopped'], saved['rows']
        restore_rng(saved['rng'])
    json_write(directory / 'protocol.json', plan)
    def save():
        torch_write(last, dict(signature=plan['signature'], actor=actor.state_dict(), optimizer=optimizer.state_dict(),
            sampler=sampler.state_dict(), step=step, bad_entropy=bad_entropy, stopped=stopped, rows=rows, rng=rng_state()))
    budgets = sorted(set([*map(int, cfg.bc.snapshots), int(cfg.bc.updates)]))
    if stop_after is not None:
        if stop_after not in budgets:
            raise ValueError('stop_after must name a BC snapshot')
        budgets = [v for v in budgets if v <= stop_after]
    for budget in budgets:
        if any(row['budget'] == budget for row in rows):
            path = directory / f'bc_u{budget}.pt'
            if not path.is_file() or file_digest(path) != next(r['sha256'] for r in rows if r['budget'] == budget):
                raise ValueError('Completed BC checkpoint changed or missing')
            continue
        actor.train()
        while step < budget and not stopped:
            batch = subset(train['tensors'], sampler.next())
            loss, metrics = actor.supervised_loss(batch['obs'], batch['actions'], cfg.bc.objective, float(cfg.agent.bc_pre_mse_coef))
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite BC loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            parameters = [p for p in actor.parameters() if p.grad is not None]
            norm = torch.stack([p.grad.square().sum() for p in parameters]).sum().sqrt()
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite BC gradient')
            if cfg.agent.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(parameters, cfg.agent.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            # Separate diagnostics RNG; enabling entropy monitoring cannot change SGD noise.
            with torch.no_grad(), preserved_rng():
                torch.manual_seed(int(cfg.seed) + 100000 + step)
                entropy = float(-actor.sample(batch['obs'])[1].mean())
            bad_entropy = bad_entropy + 1 if cfg.bc.entropy_floor is not None and entropy < cfg.bc.entropy_floor else 0
            stopped = step >= cfg.bc.min_updates and bad_entropy >= cfg.bc.entropy_patience
            if step % cfg.bc.log_every == 0 or stopped:
                event(directory, 'bc', updates=step, loss=float(loss.detach()), gradient_norm=float(norm), entropy=entropy,
                      stopped=stopped, **{k: float(v) for k, v in metrics.items()})
            if step % cfg.bc.checkpoint_every == 0:
                save()
        actor.eval()
        reward = CoherentReward(actor, cfg.reward.prior, bool(cfg.reward.per_action_dim)).to(cfg.device)
        with preserved_rng():
            diagnostics = dict(train=density_metrics(actor, train['tensors']),
                holdout=density_metrics(actor, holdout['tensors']) if holdout else None,
                deterministic=evaluate(cfg, actor, reward), stochastic=evaluate(cfg, actor, reward, True))
        path = directory / f'bc_u{budget}.pt'
        torch_write(path, export_checkpoint(actor, cfg, spec, train['provenance'], step, budget, diagnostics))
        rows.append(dict(budget=budget, updates=step, stopped=stopped, checkpoint=str(path.resolve()),
            sha256=file_digest(path), actor_digest=module_digest(actor), parameters=sum(p.numel() for p in actor.parameters()), **diagnostics))
        event(directory, 'bc_evaluation', budget=budget, updates=step, stopped=stopped,
              deterministic_return=diagnostics['deterministic']['mean_return'], stochastic_return=diagnostics['stochastic']['mean_return'])
        json_write(directory / 'summary.json', dict(format=FORMAT, rows=rows, no_reward_based_selection=True))
        save()
    return rows


def rl_configuration(cfg):
    result = OmegaConf.to_container(cfg.rl, resolve=True)
    result.update(gamma=float(cfg.gamma), seed=int(cfg.seed), reward_scale=float(cfg.reward.scale),
                  per_action_dim=bool(cfg.reward.per_action_dim))
    return result


def train_rl(prepared, checkpoint, directory, resume=False, stop_after=None):
    cfg, spec, train, holdout, _, _, plan = prepared
    state, reference, _ = load_checkpoint(checkpoint, cfg.device)
    if state['spec'] != spec or state['pretraining']['provenance']['sha256'] != train['provenance']['sha256'] or set(state['pretraining']['provenance']['episode_ids']) != set(train['provenance']['episode_ids']):
        raise ValueError('RL checkpoint training data/spec differs')
    override = cfg.rl.get('reward_prior_override')
    if ((state['reward_prior'] != cfg.reward.prior and override != cfg.reward.prior)
            or state['config']['reward']['scale'] != cfg.reward.scale):
        raise ValueError('RL reward definition differs from the exported BC checkpoint')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    seed_all(int(cfg.seed) + 707)
    learner = CoherentLearner(reference, rl_configuration(cfg), cfg.reward.prior)
    seed_all(int(cfg.seed) + 909)  # actor-initialization ablations share later noise streams
    replay = Replay(int(cfg.rl.replay_capacity), spec['obs_dim'], len(spec['action_low']), int(cfg.seed) + 2001)
    data_rng = np.random.default_rng(int(cfg.seed) + 2002)
    step, rows, resumes = 0, [], 0
    signature = hashlib.sha256((plan['signature'] + file_digest(checkpoint)).encode()).hexdigest()
    last = directory / 'last.pt'
    probe = train['tensors']['obs'][:128]
    with torch.no_grad():
        initialization = dict(mean_max_difference=float((learner.actor.deterministic(probe) - reference.deterministic(probe)).abs().max()),
            initial_kl=float(gaussian_kl(learner.actor, reference, probe).mean()),
            reward_prior=cfg.reward.prior, reward_scale=cfg.reward.scale, beta_actual=learner.beta_actual,
            reference_digest=module_digest(reference), initial_reward_digest=learner.initial_reward_digest)
    if cfg.rl.warm_start and (initialization['mean_max_difference'] > 1e-6 or abs(initialization['initial_kl']) > 1e-5):
        raise RuntimeError('BC-to-RL distribution transfer failed')
    if last.exists():
        if not resume:
            raise FileExistsError('RL output exists; use resume')
        saved = torch.load(last, map_location=cfg.device, weights_only=False)
        if saved['signature'] != signature:
            raise ValueError('RL resume data/source/config/checkpoint mismatch')
        learner.load_state_dict(saved['learner'])
        replay.load_state_dict(saved['replay'])
        data_rng.bit_generator.state = saved['data_rng']
        step, rows, resumes = saved['step'], saved['rows'], saved['resumes'] + 1
        initialization = saved['initialization']
        restore_rng(saved['rng'])
    else:
        # SARSA next actions from the same trajectory; bootstrappable timeouts use BC.
        expert = {k: v.clone() for k, v in train['tensors'].items()}
        with torch.no_grad():
            unknown = ~expert['next_action_known']
            expert['next_actions'][unknown] = reference.deterministic(expert['next_obs'][unknown])
        for update in range(int(cfg.rl.critic_pretrain)):
            indices = torch.as_tensor(data_rng.integers(len(expert['obs']), size=int(cfg.rl.batch_size)), device=cfg.device)
            batch = {k: v[indices] for k, v in expert.items()}
            metrics = learner._critic_step(batch, batch, pretrain=True)
            if (update + 1) % cfg.rl.log_every == 0:
                event(directory, 'critic_pretrain', updates=update + 1, **metrics)
    json_write(directory / 'protocol.json', dict(**plan, checkpoint=str(Path(checkpoint).resolve()),
        checkpoint_sha256=file_digest(checkpoint), initialization=initialization,
        actual_reference_architecture=reference.architecture_settings(), reward_prior_override=override,
        resume_semantics='replay/optimizers/RNG restored; simulator restarts at a fresh episode',
        fixed_reward=not cfg.rl.refine_reward, critic_units='raw log ratio / d; external scale applied to recorded rewards and beta'))
    def save():
        learner.verify_frozen()
        torch_write(last, dict(signature=signature, learner=learner.state_dict(), replay=replay.state_dict(),
            data_rng=data_rng.bit_generator.state, step=step, rows=rows, resumes=resumes,
            initialization=initialization, rng=rng_state()))
        torch_write(directory / 'policy.pt', dict(format='copt-csil-policy-v1', actor=learner.actor.state_dict(),
            actor_architecture=learner.actor.architecture_settings(), actor_observation=learner.actor.observation_settings(),
            spec=spec, step=step, reward_digest=module_digest(learner.reward), config=OmegaConf.to_container(cfg, resolve=True)))
        reward_state = export_checkpoint(learner.reward.actor, cfg, spec, train['provenance'], learner.updates, step)
        reward_state['training_stage'] = 'rl_reward_refinement' if cfg.rl.refine_reward else 'frozen_bc_reward'
        reward_state['bc_source_updates'] = state['pretraining']['updates']
        torch_write(directory / 'reward.pt', reward_state)
    if not last.exists():
        with preserved_rng():
            initial_eval = evaluate(cfg, learner.actor, learner.reward)
        rows.append(dict(step=0, **initial_eval))
        event(directory, 'rl_evaluation', step=0, mean_return=initial_eval['mean_return'], mean_length=initial_eval['mean_length'])
        save()
    limit = int(cfg.rl.steps if stop_after is None else stop_after)
    if not step <= limit <= cfg.rl.steps:
        raise ValueError('RL stop_after must be between saved step and total budget')
    env = make_bc_env(cfg)
    obs, _ = env.reset(seed=int(cfg.seed) + 300000 + step)
    episode_return, episode_length = 0., 0
    try:
        while step < limit:
            with torch.no_grad():
                action = learner.actor.sample(torch.as_tensor(obs, dtype=torch.float32, device=cfg.device)[None])[0][0].cpu().numpy()
            next_obs, true_reward, term, trunc, _ = env.step(action)
            replay.add(obs, action, next_obs, term, trunc)
            obs = next_obs
            step += 1
            episode_return += float(true_reward)
            episode_length += 1
            if term or trunc:
                event(directory, 'rollout', step=step, true_return=episode_return, length=episode_length,
                      terminated=bool(term), truncated=bool(trunc))
                obs, _ = env.reset()
                episode_return, episode_length = 0., 0
            metrics = None
            if step >= cfg.rl.learn_after:
                for _ in range(int(cfg.rl.updates_per_step)):
                    batch = mixed_batch(replay, train['tensors'], int(cfg.rl.batch_size), float(cfg.rl.demo_fraction), data_rng, cfg.device)
                    indices = torch.as_tensor(data_rng.integers(len(train['dataset']), size=int(cfg.rl.batch_size)), device=cfg.device)
                    expert = {k: v[indices] for k, v in train['tensors'].items()}
                    metrics = learner.update(batch, expert)
            if metrics is not None and step % cfg.rl.log_every == 0:
                event(directory, 'rl', step=step, updates=learner.updates, **metrics)
            if step % cfg.eval.interval == 0 or step == limit:
                with preserved_rng():
                    result = evaluate(cfg, learner.actor, learner.reward)
                    stochastic = evaluate(cfg, learner.actor, learner.reward, True)
                    fitting = density_metrics(learner.actor, train['tensors'])
                rows.append(dict(step=step, stochastic=stochastic, fitting=fitting, **result))
                event(directory, 'rl_evaluation', step=step, mean_return=result['mean_return'],
                      mean_length=result['mean_length'], stochastic_return=stochastic['mean_return'])
                json_write(directory / 'summary.json', dict(rows=rows, fixed_reward=not cfg.rl.refine_reward,
                    initial_reward_digest=learner.initial_reward_digest, final_reward_digest=module_digest(learner.reward),
                    reference_unchanged=module_digest(learner.reference) == learner.reference_digest,
                    updates=learner.updates, simulator_restarts=resumes))
            if step % cfg.rl.checkpoint_every == 0 or step == limit:
                save()
    finally:
        env.close()
    return rows
