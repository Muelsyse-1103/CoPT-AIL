"""Reference runtime. Reuses read-only data/utilities, owns all training state."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from agent.coherent import Replay, mixed_batch
from module.coherent import CoherentReward, gaussian_kl
from scripts import csil_experiment as shared
from wrappers.fixed_bc_wrapper import make_bc_env, module_digest
from wrappers.fixed_bc_wrapper import environment_spec
from dataset.bc_dataset import file_digest
from train_fixed_bc import fit_bc_observation
from csil_reference.models import ActorSettings, build_actor
from csil_reference.learner import ReferenceLearner

ROOT = shared.ROOT
FORMAT = 'copt-csil-reference-bc-v1'
FAMILY = 'copt-csil-reference-study-v1'
SOURCES = ['module/coherent.py', 'agent/coherent.py', 'scripts/csil_experiment.py',
    'module/rot.py', 'module/critic.py', 'module/net.py', 'dataset/bc_dataset.py',
    'wrappers/fixed_bc_wrapper.py', 'train_fixed_bc.py', 'conf/fixed_bc.yaml',
    'conf/fixed_bc_repaired.yaml', 'conf/fixed_csil.yaml', 'conf/agent/bc.yaml', 'conf/env/hopper.yaml',
    'csil_reference/__init__.py', 'csil_reference/models.py',
    'csil_reference/learner.py', 'csil_reference/experiment.py', 'csil_reference/suite.py',
    'scripts/run_csil_reference.py', 'scripts/launch/run_csil_reference.sh', 'conf/csil_reference.yaml']


def configuration(overrides=()):
    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        return compose(config_name='csil_reference', overrides=list(overrides))


def prepare(cfg):
    if cfg.bc.entropy_floor is not None or cfg.bc.calibrate_from or cfg.bc.objective != 'faithful':
        raise ValueError('Reference ladder uses faithful BC at fixed budgets, without entropy stopping/calibration')
    if not math.isfinite(cfg.bc.learning_rate) or cfg.bc.learning_rate <= 0:
        raise ValueError('BC learning_rate must be positive')
    if cfg.bc.sampler not in ('shuffle', 'replacement'):
        raise ValueError('Unknown BC sampler')
    if cfg.reference.critic_kind not in ('copt', 'acme_single') or cfg.reference.kl_estimator not in ('sampled', 'analytic'):
        raise ValueError('Unknown critic or KL estimator')
    if cfg.reference.reward_optimizer not in ('sgd', 'adam'):
        raise ValueError('Unknown reward optimizer')
    if not math.isfinite(cfg.reference.critic_pretrain_lr) or cfg.reference.critic_pretrain_lr <= 0:
        raise ValueError('Invalid critic pretraining learning rate')
    if cfg.rl.checkpoint_update not in set(cfg.bc.snapshots) | {cfg.bc.updates}:
        raise ValueError('RL source budget must be a declared BC snapshot')
    if cfg.csil.architecture != 'hetstat' or cfg.csil.activation != 'triangle' or cfg.csil.fixed_std is not None:
        raise ValueError('Reference ladder fixes the HetStat triangle architecture and learned covariance')
    shared.validate_config(cfg)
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
    train = shared.read_transitions(Path(cfg.expert.path), spec, int(cfg.expert.demos), int(cfg.expert.seed),
                                    bool(cfg.expert.allow_smoke), cfg.device)
    holdout = None
    if cfg.holdout:
        with np.load(cfg.holdout, allow_pickle=False) as z:
            count = len(np.unique(z['episode_id']))
        holdout = shared.read_transitions(Path(cfg.holdout), spec, count, 0, bool(cfg.expert.allow_smoke), cfg.device)
        if train['metadata'].get('source_dataset') != holdout['metadata'].get('source_dataset'):
            raise ValueError('Training/holdout source mismatch')
        if set(train['provenance']['episode_ids']) & set(holdout['provenance']['episode_ids']):
            raise ValueError('Training/holdout episode overlap')
    observation = fit_bc_observation(train['dataset'])
    settings = ActorSettings(spec['obs_dim'], len(spec['action_low']), architecture='hetstat',
        feature_dim=int(cfg.agent.bc_feature_dim), hidden_dim=int(cfg.agent.bc_hidden_dim),
        hidden_sizes=tuple(cfg.csil.hidden_sizes), bottleneck=int(cfg.csil.bottleneck),
        stationary_features=int(cfg.csil.stationary_features), activation='triangle',
        triangle_version=cfg.csil.triangle_version, prior_variance=float(cfg.csil.prior_variance),
        min_variance=float(cfg.csil.min_variance), fixed_std=None, initial_std=float(cfg.csil.initial_std),
        log_std_bounds=tuple(cfg.agent.log_std_bounds), density_mode=cfg.reference.density_mode,
        boundary_threshold=float(cfg.reference.boundary_threshold))
    config = OmegaConf.to_container(cfg, resolve=True)
    for name in ('output_dir', 'resume', 'checkpoint'):
        config.pop(name, None)
    import gymnasium, mujoco
    protocol = dict(format=FAMILY, config=config, spec=spec, architecture=asdict(settings), observation=observation,
        train=train['provenance'], holdout=holdout['provenance'] if holdout else None,
        sources={p: file_digest(ROOT / p) for p in SOURCES}, upstream=shared.UPSTREAM,
        runtime=dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
            gymnasium=gymnasium.__version__, mujoco=mujoco.__version__, device=cfg.device, threads=cfg.torch_threads))
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    return cfg, spec, train, holdout, observation, settings, dict(protocol=protocol, signature=signature)


class ReplacementBatches:
    def __init__(self, length, batch_size, seed):
        self.length, self.batch_size = length, batch_size
        self.generator = torch.Generator().manual_seed(seed)

    def next(self):
        return torch.randint(self.length, (self.batch_size,), generator=self.generator)

    def state_dict(self):
        return dict(generator=self.generator.get_state(), length=self.length, batch_size=self.batch_size)

    def load_state_dict(self, state):
        if (state['length'], state['batch_size']) != (self.length, self.batch_size):
            raise ValueError('Sampler dimensions changed')
        self.generator.set_state(state['generator'].cpu())


def contract(state):
    return dict(shared.contract(state), family=state['family'], bc_protocol=state['bc_protocol'],
        config=state['config'], training_stage=state['training_stage'], rl_steps=state['rl_steps'],
        bc_source_sha256=state['bc_source_sha256'])


def export_checkpoint(actor, cfg, spec, provenance, updates, budget):
    state = shared.export_checkpoint(actor, cfg, spec, provenance, updates, budget)
    state.update(format=FORMAT, family=FAMILY, training_stage='bc', rl_steps=0, bc_source_sha256=None,
                 bc_protocol=dict(learning_rate=float(cfg.bc.learning_rate), sampler=cfg.bc.sampler))
    state['contract_sha256'] = hashlib.sha256(json.dumps(contract(state), sort_keys=True).encode()).hexdigest()
    return state


def load_checkpoint(path, device='cpu'):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('format') != FORMAT or state.get('family') != FAMILY:
        raise ValueError('Expected an isolated CSIL reference checkpoint; historical formats are not reinterpreted')
    if hashlib.sha256(json.dumps(contract(state), sort_keys=True).encode()).hexdigest() != state['contract_sha256']:
        raise ValueError('Reference checkpoint metadata changed')
    actor = build_actor(state['actor_architecture'], state['actor_observation'], state['actor'], device).eval()
    if actor.distribution_settings() != state['actor_distribution'] or module_digest(actor) != state['pretraining']['actor_after']:
        raise ValueError('Reference checkpoint distribution or weights changed')
    cfg = OmegaConf.create(state['config'])
    if state['reward_prior'] != cfg.reward.prior or state['reward_scale'] != (1 / actor.settings.action_dim if cfg.reward.per_action_dim else 1.):
        raise ValueError('Reference reward definition changed')
    reward = CoherentReward(actor, state['reward_prior'], cfg.reward.per_action_dim).to(device)
    return state, actor, reward


@torch.no_grad()
def evaluate(cfg, actor, reward, stochastic=False):
    env = make_bc_env(cfg)
    device = next(actor.parameters()).device
    generator = torch.Generator().manual_seed(int(cfg.eval.seed) + 2027)
    rows = []
    try:
        for episode in range(int(cfg.eval.episodes)):
            obs, _ = env.reset(seed=int(cfg.eval.seed) + episode)
            start_position = float(env.unwrapped.data.qpos[0])
            total, learning, length = 0., 0., 0
            startup = dict(true_return=0., learning_return=0., speed=0., action_abs=0., latent_std=0.)
            components = dict(reward_forward=0., reward_survive=0., reward_ctrl=0.)
            while True:
                x = torch.as_tensor(obs, dtype=torch.float32, device=device)[None]
                if stochastic:
                    noise = torch.randn((1, actor.settings.action_dim), generator=generator).to(device)
                    action = actor.sample(x, noise)[0][0].cpu().numpy()
                else:
                    action = actor.deterministic(x)[0].cpu().numpy()
                predicted = float(reward(x, torch.as_tensor(action, device=device)[None])) * float(cfg.reward.scale)
                following, true, term, trunc, info = env.step(action)
                total += float(true); learning += predicted; length += 1
                for key in components:
                    components[key] += float(info.get(key, 0.))
                if length <= 30:
                    startup['true_return'] += float(true); startup['learning_return'] += predicted
                    startup['speed'] += float(info.get('x_velocity', 0.))
                    startup['action_abs'] += float(np.abs(action).mean())
                    startup['latent_std'] += float(actor.params(x)[1].exp().mean())
                obs = following
                if term or trunc:
                    break
            startup['steps'] = min(length, 30)
            for key in ('speed', 'action_abs', 'latent_std'):
                startup[key] /= startup['steps']
            rows.append(dict(true_return=total, learning_return=learning, length=length,
                terminated=bool(term), truncated=bool(trunc), startup=startup, reward_components=components,
                displacement=float(env.unwrapped.data.qpos[0]) - start_position))
    finally:
        env.close()
    return dict(episodes=rows, mean_return=float(np.mean([r['true_return'] for r in rows])),
        mean_length=float(np.mean([r['length'] for r in rows])),
        early30_fraction=float(np.mean([r['length'] <= 30 for r in rows])), stochastic_policy=stochastic)


def train_bc(prepared, directory, resume=False, stop_after=None):
    cfg, spec, train, holdout, observation, settings, plan = prepared
    directory = Path(directory)
    last = directory / 'last.pt'
    if directory.exists() and any(directory.iterdir()) and not (resume and last.exists()):
        raise FileExistsError('Reference BC output exists; resume requires its own last.pt')
    directory.mkdir(parents=True, exist_ok=True)
    shared.seed_all(int(cfg.seed))
    actor = build_actor(asdict(settings), observation, device=cfg.device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=float(cfg.bc.learning_rate), betas=tuple(cfg.agent.actor_betas))
    sampler_class = ReplacementBatches if cfg.bc.sampler == 'replacement' else shared.ShuffledBatches
    sampler = sampler_class(len(train['dataset']), int(cfg.train.batch), int(cfg.seed))
    step, rows = 0, []
    if last.exists():
        saved = torch.load(last, map_location=cfg.device, weights_only=False)
        if saved['family'] != FAMILY or saved['signature'] != plan['signature']:
            raise ValueError('Reference BC resume source/config/data mismatch')
        actor.load_state_dict(saved['actor'], strict=True); optimizer.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler']); step, rows = saved['step'], saved['rows']
        shared.restore_rng(saved['rng'])
    budgets = sorted(set(map(int, cfg.bc.snapshots)) | {int(cfg.bc.updates)})
    if stop_after is not None:
        if stop_after not in budgets or stop_after < step:
            raise ValueError('BC stop-after must be a snapshot at or after the saved step')
        budgets = [x for x in budgets if x <= stop_after]
    shared.json_write(directory / 'protocol.json', plan)
    def save():
        shared.torch_write(last, dict(family=FAMILY, signature=plan['signature'], actor=actor.state_dict(),
            optimizer=optimizer.state_dict(), sampler=sampler.state_dict(), step=step, rows=rows, rng=shared.rng_state()))
    for budget in budgets:
        existing = next((r for r in rows if r['budget'] == budget), None)
        if existing is not None:
            if file_digest(directory / f'bc_u{budget}.pt') != existing['sha256']:
                raise ValueError('Reference BC completed checkpoint changed')
            continue
        actor.train()
        while step < budget:
            batch = shared.subset(train['tensors'], sampler.next())
            loss, metrics = actor.supervised_loss(batch['obs'], batch['actions'], cfg.bc.objective, cfg.agent.bc_pre_mse_coef)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite reference BC loss')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            norm = torch.stack([p.grad.square().sum() for p in actor.parameters() if p.grad is not None]).sum().sqrt()
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite reference BC gradient')
            if cfg.agent.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.agent.max_grad_norm, error_if_nonfinite=True)
            optimizer.step(); step += 1
            if any(not torch.isfinite(p).all() for p in actor.parameters()):
                raise FloatingPointError('Nonfinite reference BC parameter')
            if step % cfg.bc.log_every == 0:
                shared.event(directory, 'bc', updates=step, batch_size=len(batch['obs']),
                    learning_rate=float(cfg.bc.learning_rate), loss=float(loss.detach()), gradient_norm=float(norm),
                    **{k: float(v) for k, v in metrics.items()})
            if step % cfg.bc.checkpoint_every == 0:
                save()
        actor.eval()
        reward = CoherentReward(actor, cfg.reward.prior, cfg.reward.per_action_dim).to(cfg.device)
        with shared.preserved_rng():
            diagnostics = dict(train=shared.density_metrics(actor, train['tensors']),
                holdout=shared.density_metrics(actor, holdout['tensors']) if holdout else None,
                deterministic=evaluate(cfg, actor, reward), stochastic=evaluate(cfg, actor, reward, True))
        path = directory / f'bc_u{budget}.pt'
        shared.torch_write(path, export_checkpoint(actor, cfg, spec, train['provenance'], step, budget))
        rows.append(dict(budget=budget, updates=step, stopped=False, checkpoint=str(path.resolve()), sha256=file_digest(path),
            actor_digest=module_digest(actor), parameters=sum(p.numel() for p in actor.parameters()), **diagnostics))
        shared.json_write(directory / 'summary.json', dict(format=FORMAT, rows=rows, checkpoint_selection='fixed budgets'))
        shared.event(directory, 'bc_evaluation', updates=step, deterministic_return=diagnostics['deterministic']['mean_return'],
                     stochastic_return=diagnostics['stochastic']['mean_return'], early30=diagnostics['deterministic']['early30_fraction'])
        save()
    return rows


def learner_config(cfg):
    result = shared.rl_configuration(cfg)
    result.update(OmegaConf.to_container(cfg.reference, resolve=True))
    return result


def train_rl(prepared, checkpoint, directory, resume=False, stop_after=None):
    cfg, spec, train, _, _, _, plan = prepared
    state, reference, _ = load_checkpoint(checkpoint, cfg.device)
    provenance = state['pretraining']['provenance']
    if (state['spec'] != spec or provenance['sha256'] != train['provenance']['sha256'] or
            set(provenance['episode_ids']) != set(train['provenance']['episode_ids'])):
        raise ValueError('Reference RL source data/spec differ')
    if state['training_stage'] != 'bc' or state['pretraining']['updates'] != cfg.rl.checkpoint_update:
        raise ValueError('RL requires the explicitly declared BC budget')
    if state['reward_prior'] != cfg.reward.prior or state['config']['reward']['scale'] != cfg.reward.scale:
        raise ValueError('RL source reward definition differs')
    directory = Path(directory)
    last = directory / 'last.pt'
    if directory.exists() and any(directory.iterdir()) and not (resume and last.exists()):
        raise FileExistsError('Reference RL output exists; use its matching resume state')
    directory.mkdir(parents=True, exist_ok=True)
    shared.seed_all(int(cfg.seed) + 707)
    learner = ReferenceLearner(reference, learner_config(cfg), cfg.reward.prior)
    shared.seed_all(int(cfg.seed) + 909)
    replay = Replay(int(cfg.rl.replay_capacity), spec['obs_dim'], len(spec['action_low']), int(cfg.seed) + 2001)
    rng = np.random.default_rng(int(cfg.seed) + 2002)
    signature = hashlib.sha256((plan['signature'] + file_digest(checkpoint)).encode()).hexdigest()
    step, rows, resumes = 0, [], 0
    initial = dict(checkpoint_sha256=file_digest(checkpoint), bc_updates=state['pretraining']['updates'])
    if last.exists():
        saved = torch.load(last, map_location=cfg.device, weights_only=False)
        if saved['family'] != FAMILY or saved['signature'] != signature:
            raise ValueError('Reference RL resume source/config/checkpoint mismatch')
        learner.load_state_dict(saved['learner']); replay.load_state_dict(saved['replay'])
        rng.bit_generator.state = saved['data_rng']
        step, rows, resumes, initial = saved['step'], saved['rows'], saved['resumes'] + 1, saved['initialization']
        shared.restore_rng(saved['rng'])
    else:
        expert = {k: v.clone() for k, v in train['tensors'].items()}
        with torch.no_grad():
            unknown = ~expert['next_action_known']
            expert['next_actions'][unknown] = reference.deterministic(expert['next_obs'][unknown])
        for update in range(int(cfg.rl.critic_pretrain)):
            indices = torch.as_tensor(rng.integers(len(expert['obs']), size=int(cfg.train.batch)), device=cfg.device)
            metrics = learner.pretrain_step(shared.subset(expert, indices))
            if (update + 1) % cfg.rl.log_every == 0:
                shared.event(directory, 'critic_pretrain', updates=update + 1, **metrics)
        learner.finish_pretraining()
        with torch.no_grad():
            x = train['tensors']['obs'][:128]
            initial.update(mean_max_difference=float((learner.actor.deterministic(x) - reference.deterministic(x)).abs().max()),
                initial_kl=float(gaussian_kl(learner.actor, reference, x).mean()),
                online_critic_optimizer_states=len(learner.critic_optimizer.state),
                pretrain_optimizer_states=len(learner.pretrain_optimizer.state))
        if initial['mean_max_difference'] > 1e-6 or abs(initial['initial_kl']) > 1e-5:
            raise RuntimeError('BC-to-RL transfer changed the initial policy')
    limit = int(cfg.rl.steps if stop_after is None else stop_after)
    if not step <= limit <= cfg.rl.steps:
        raise ValueError('RL stop-after outside saved/total budget')
    shared.json_write(directory / 'protocol.json', dict(**plan, initialization=initial,
        checkpoint=str(Path(checkpoint).resolve()), checkpoint_sha256=file_digest(checkpoint),
        fixed_reward=not cfg.rl.refine_reward, simulator_resume='fresh reset; replay/optimizers/RNG restored'))
    def save():
        learner.verify_frozen()
        shared.torch_write(last, dict(family=FAMILY, signature=signature, learner=learner.state_dict(), replay=replay.state_dict(),
            data_rng=rng.bit_generator.state, step=step, rows=rows, resumes=resumes, initialization=initial, rng=shared.rng_state()))
        exported = export_checkpoint(learner.reward.actor, cfg, spec, train['provenance'], initial['bc_updates'], initial['bc_updates'])
        exported.update(training_stage='refined_reward' if cfg.rl.refine_reward else 'frozen_reward', rl_steps=step,
                        bc_source_sha256=initial['checkpoint_sha256'])
        exported['contract_sha256'] = hashlib.sha256(json.dumps(contract(exported), sort_keys=True).encode()).hexdigest()
        shared.torch_write(directory / 'reward.pt', exported)
        shared.torch_write(directory / 'policy.pt', dict(family=FAMILY, actor=learner.actor.state_dict(),
            actor_architecture=learner.actor.architecture_settings(), actor_observation=learner.actor.observation_settings(),
            step=step, spec=spec, bc_source_sha256=initial['checkpoint_sha256']))
    if not last.exists():
        with shared.preserved_rng():
            rows.append(dict(step=0, **evaluate(cfg, learner.actor, learner.reward)))
        save()
    env = make_bc_env(cfg)
    obs, _ = env.reset(seed=int(cfg.seed) + 300000 + step)
    total, length = 0., 0
    try:
        while step < limit:
            with torch.no_grad():
                action = learner.actor.sample(torch.as_tensor(obs, dtype=torch.float32, device=cfg.device)[None])[0][0].cpu().numpy()
            following, true, term, trunc, _ = env.step(action)
            replay.add(obs, action, following, term, trunc)
            step += 1; total += float(true); length += 1; obs = following
            if term or trunc:
                shared.event(directory, 'rollout', step=step, true_return=total, length=length)
                obs, _ = env.reset(); total, length = 0., 0
            metrics = None
            if step >= cfg.rl.learn_after:
                for _ in range(int(cfg.rl.updates_per_step)):
                    batch = mixed_batch(replay, train['tensors'], int(cfg.rl.batch_size), float(cfg.rl.demo_fraction), rng, cfg.device)
                    indices = torch.as_tensor(rng.integers(len(train['dataset']), size=int(cfg.train.batch)), device=cfg.device)
                    metrics = learner.update(batch, shared.subset(train['tensors'], indices))
            if metrics is not None and step % cfg.rl.log_every == 0:
                shared.event(directory, 'rl', step=step, updates=learner.updates, **metrics)
            if step % cfg.eval.interval == 0 or step == limit:
                with shared.preserved_rng():
                    result = evaluate(cfg, learner.actor, learner.reward)
                    stochastic = evaluate(cfg, learner.actor, learner.reward, True)
                rows.append(dict(step=step, stochastic=stochastic, **result))
                shared.event(directory, 'rl_evaluation', step=step, mean_return=result['mean_return'],
                             stochastic_return=stochastic['mean_return'], early30=result['early30_fraction'])
                shared.json_write(directory / 'summary.json', dict(rows=rows, fixed_reward=not cfg.rl.refine_reward,
                    initial_reward_digest=learner.initial_reward_digest, final_reward_digest=module_digest(learner.reward),
                    reference_unchanged=module_digest(learner.reference) == learner.reference_digest, updates=learner.updates,
                    bc_source_sha256=initial['checkpoint_sha256'], simulator_restarts=resumes))
            if step % cfg.rl.checkpoint_every == 0 or step == limit:
                save()
    finally:
        env.close()
    return rows
