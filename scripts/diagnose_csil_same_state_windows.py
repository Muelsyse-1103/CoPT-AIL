"""Paired, frozen Hopper recovery interventions using an exact MuJoCo restore."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations
import math
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf
from scipy.special import log_ndtr
import torch

from csil_reference.experiment import load_checkpoint
from csil_reference.models import build_actor
from module.rot import tanh_log_abs_det_jacobian
from reward_benchmark.common import input_record, new_directory, read_json, runtime, verify_inputs, write_json
from scripts.audit_bc_action_branches import check_restore, restore, snapshot
from wrappers.fixed_bc_wrapper import environment_spec, make_bc_env, module_digest


ROOT = Path(__file__).resolve().parents[1]
MODELS = ('bc4000', 'bc400')
POLICIES = {'high4000': ('bc4000', 1, 40000), 'high400': ('bc400', 0, 40000),
            'low400': ('bc400', 1, 50000)}
CANDIDATES = ('bc_mean', 'bc_sample', *POLICIES, 'max_bc4000', 'max_bc400')
TAILS = ('high4000', 'high400')
WINDOWS = (5, 10)
FIRST_SEED = 84100
GAP = .25
ABSORBING_VALUES = (-10, -100)
COMPONENTS = ('gaussian', 'jacobian', 'tail_correction', 'prior')
METRICS = ('window', 'full', 'full_shared_kl', 'full_abs10', 'full_abs100',
           'window_half_residual', 'window_gaussian_residual')


def load_inputs(audit):
    manifest = read_json(audit)
    selected = {}
    for name, (arm, seed, step) in POLICIES.items():
        suffix = ('jobs', arm, f's{seed}', f'policy_u{step}.pt')
        selected[name], = [row for row in manifest['input_checkpoints'] if Path(row['path']).parts[-4:] == suffix]
    records = [manifest['train'], manifest['reference'], *manifest['rewards'].values(), *selected.values()]
    verify_inputs(records)
    actors, rewards = {}, {}
    for name in MODELS:
        record = manifest['rewards'][name]
        state, actor, reward = load_checkpoint(record['path'])
        provenance = state['pretraining']['provenance']
        if (provenance['episode_ids'] != [987] or provenance['transitions'] != 1000
                or provenance['sha256'] != manifest['train']['sha256']
                or state['pretraining']['updates'] != int(name[2:])
                or actor.settings.density_mode != 'acme_tail' or reward.prior != 'uniform'):
            raise ValueError(f'Unexpected reward contract for {name}')
        rewards[name] = reward
        if name == 'bc4000':
            if record != manifest['reference']:
                raise ValueError('Unexpected shared BC reference')
            cfg, spec = OmegaConf.create(state['config']), state['spec']
            actors['bc_mean'] = actors['bc_sample'] = actor
    for name, record in selected.items():
        state = torch.load(record['path'], weights_only=True, map_location='cpu')
        arm, _, step = POLICIES[name]
        if (state['step'] != step or state['spec'] != spec or state['roles']['reward'] != manifest['rewards'][arm]
                or state['roles']['kl_reference'] != manifest['reference']):
            raise ValueError(f'Unexpected policy provenance for {name}')
        actors[name] = build_actor(state['actor_architecture'], state['actor_observation'], state['actor']).eval()
    if float(cfg.gamma) != manifest['gamma'] or cfg.rl.refine_reward:
        raise ValueError('Expected the frozen reference experiment')
    return cfg, spec, actors, rewards, manifest['gamma'], manifest['beta_raw'], records


def decompose(mean, log_std, action, threshold):
    """Exact Acme-tail log-density via an interior score plus a tail correction."""
    u = action.clamp(-threshold, threshold)
    z, sigma = u.atanh(), log_std.exp()
    gaussian = -.5 * (((z - mean) / sigma).square() + 2 * log_std + math.log(2 * math.pi))
    jacobian = (-tanh_log_abs_det_jacobian(z)).expand_as(gaussian)
    z_bound = math.atanh(threshold)
    log_bin = math.log1p(-threshold)
    left = torch.special.log_ndtr((-z_bound - mean) / sigma) - log_bin
    right = torch.special.log_ndtr((mean - z_bound) / sigma) - log_bin
    correction = torch.where(u <= -threshold, left - gaussian - jacobian,
                    torch.where(u >= threshold, right - gaussian - jacobian, torch.zeros_like(gaussian)))
    return torch.stack((gaussian, jacobian, correction), dim=-2)


def maximizing_action(mean, log_std, threshold):
    """Evaluate all stationary interior candidates plus the two tail bins."""
    mu, sigma = mean.numpy().astype(np.float64), log_std.exp().numpy().astype(np.float64)
    edge = float(np.nextafter(np.float32(threshold), np.float32(0)))
    limit = np.arctanh(edge)
    slope = 2 * sigma**2
    turn = np.minimum(np.arccosh(np.sqrt(np.maximum(slope, 1))), limit)
    limits = np.stack((np.full_like(mu, -limit), -turn, turn, np.full_like(mu, limit)), axis=-1)
    lower, upper = limits[..., :-1].copy(), limits[..., 1:].copy()
    center, multiplier = mu[..., None], slope[..., None]
    lower_negative = lower - center - multiplier * np.tanh(lower) <= 0
    # z - mu - 2*sigma^2*tanh(z) is monotonic inside each interval.
    for _ in range(24):
        middle = (lower + upper) / 2
        negative = middle - center - multiplier * np.tanh(middle) <= 0
        same_side = negative == lower_negative
        lower, upper = np.where(same_side, middle, lower), np.where(same_side, upper, middle)
    roots = np.tanh((lower + upper) / 2).clip(-edge, edge)
    regular = np.concatenate((roots, np.stack((np.full_like(mu, -edge), np.full_like(mu, edge),
                              np.tanh(mu).clip(-edge, edge)), axis=-1)), axis=-1)
    z = np.arctanh(regular)
    score = -.5 * ((z - center) / sigma[..., None])**2 - log_std.numpy()[..., None] - .5 * math.log(2 * math.pi)
    score -= np.log1p(-regular**2)
    z_bound = math.atanh(threshold)
    tails = np.stack((log_ndtr((-z_bound - mu) / sigma), log_ndtr((mu - z_bound) / sigma)), axis=-1)
    all_scores = np.concatenate((score, tails - math.log1p(-threshold)), axis=-1)
    actions = np.concatenate((regular, np.full((*mu.shape, 1), -1.), np.full((*mu.shape, 1), 1.)), axis=-1)
    return torch.from_numpy(np.take_along_axis(actions, all_scores.argmax(axis=-1, keepdims=True), axis=-1)[..., 0]
                            .astype(np.float32))


def check_maximizer(rewards, anchors):
    x = torch.as_tensor(np.stack([a['state']['obs'] for a in anchors]), dtype=torch.float32)
    audit = {}
    for name, reward in rewards.items():
        actor = reward.actor
        mu, log_std = actor.params(x)
        threshold = actor.settings.boundary_threshold
        best = maximizing_action(mu, log_std, threshold)
        selected = decompose(mu, log_std, best, threshold).sum(-2)
        grid = torch.linspace(-1, 1, 4001)[:, None, None]
        grid_max = decompose(mu, log_std, grid, threshold).sum(-2).amax(0)
        error = float((grid_max - selected).max())
        if error > 2e-4:
            raise ValueError(f'Grid search exceeds stationary-point search: {name}, {error}')
        audit[name] = dict(max_grid_advantage=error,
                           min_gain_over_bc_mean=float((reward(x, best) - reward(x, mu.tanh())).min()))
        if audit[name]['min_gain_over_bc_mean'] < -2e-4:
            raise ValueError(f'Maximal reward below BC mean action: {name}')
    return audit


def anchors_from_policy(cfg, actors, seeds):
    env = make_bc_env(cfg)
    anchors = []
    try:
        for seed in seeds:
            for provider, time in (('high4000', 80), ('high400', 80), ('bc_mean', 100)):
                obs, _ = env.reset(seed=seed)
                healthy = []
                for step in range(time + 1):
                    if step >= 20 and env.unwrapped.is_healthy:
                        z, tilt = env.unwrapped.data.qpos[1:3]
                        # Smallest normalized margin to the height or torso-angle limit.
                        margin = min((z - .7) / .5, (.2 - abs(tilt)) / .2)
                        healthy.append((margin, step, snapshot(env.env)))
                    if step == time:
                        break
                    action = actors[provider].deterministic(torch.as_tensor(obs, dtype=torch.float32)[None])[0]
                    obs, _, terminated, truncated, _ = env.step(action.numpy())
                    if terminated or truncated:
                        break
                if not healthy:
                    raise ValueError(f'No healthy anchor for {provider}, seed {seed}')
                _, step, state = min(healthy, key=lambda row: row[0]) if provider == 'bc_mean' else healthy[-1]
                kind = 'bc_low_margin' if provider == 'bc_mean' else f'steady_{provider}'
                anchors.append(dict(id=len(anchors), seed=seed, stratum=kind, source_step=step,
                                    vertical_impulse=0., angular_impulse=0., state=state))
                if provider == 'high4000':
                    restore(env.env, state)
                    data = env.unwrapped.data
                    vertical, angular = -.35, (1 if seed % 2 == 0 else -1) * 1.25
                    data.qvel[1] += vertical
                    data.qvel[2] += angular
                    mujoco.mj_forward(env.unwrapped.model, data)
                    if not env.unwrapped.is_healthy:
                        raise ValueError(f'Perturbation immediately terminates seed {seed}')
                    anchors.append(dict(id=len(anchors), seed=seed, stratum='perturbed_high4000', source_step=step,
                                        vertical_impulse=vertical, angular_impulse=angular, state=snapshot(env.env)))
    finally:
        env.close()
    return anchors


def branch_actions(x, active, plans, t, window, continuation, actors, rewards, noises):
    actions = torch.empty((len(active), 3))
    penalty = torch.zeros(len(active))
    sources = [plans[i][1] if t < window else continuation for i in active]
    for source in sorted(set(sources)):
        selected = np.flatnonzero(np.asarray(sources) == source)
        obs = x[selected]
        if source.startswith('max_'):
            actor = rewards[source[4:]].actor
            actions[selected] = maximizing_action(*actor.params(obs), actor.settings.boundary_threshold)
        elif source == 'bc_mean':
            actions[selected] = actors[source].deterministic(obs)
        else:
            noise = torch.stack([noises[plans[active[i]][0]['id']][t, plans[active[i]][2]] for i in selected])
            action, logp, _ = actors[source].sample(obs, noise)
            actions[selected] = action
            if t >= window:
                penalty[selected] = (logp - actors['bc_mean'].log_prob(obs, action)).flatten()
    return actions, penalty.numpy()


def score_paths(rewards, observations, actions, valid, count):
    x, u = torch.from_numpy(observations[valid]), torch.from_numpy(actions[valid])
    result = {}
    for name, reward in rewards.items():
        chunks = []
        actor = reward.actor
        threshold = actor.settings.boundary_threshold
        for obs, action in zip(x.split(4096), u.split(4096), strict=True):
            mu, log_std = actor.params(obs)
            actual = decompose(mu, log_std, action, threshold).sum(-1) * reward.scale
            mean = decompose(mu, log_std, mu.tanh(), threshold).sum(-1) * reward.scale
            prior = torch.full((len(obs), 1), actor.settings.action_dim * math.log(2) * reward.scale)
            raw = reward(obs, action)
            np.testing.assert_allclose(actual.sum(-1, keepdim=True) + prior, raw, rtol=2e-5, atol=2e-5)
            base = (mean.sum(-1, keepdim=True) + prior)
            chunks.append(torch.cat((raw, base, actual, prior, actual - mean), dim=1).numpy())
        values = np.concatenate(chunks).astype(np.float64)
        traces = np.zeros((*valid.shape, values.shape[-1]))
        traces[valid] = values
        assert np.array_equal(valid.sum(1), count)
        result[name] = traces
    return result


def rollout(envs, plans, window, continuation, actors, rewards, noises, horizon, gamma, beta):
    size = len(plans)
    observations = np.zeros((size, horizon, 11), dtype=np.float32)
    actions = np.zeros((size, horizon, 3), dtype=np.float32)
    physical = np.zeros((size, horizon, 5))
    penalties = np.zeros((size, horizon))
    count, term, trunc = np.zeros(size, int), np.zeros(size, bool), np.zeros(size, bool)
    start_x = np.empty(size)
    current = np.empty((size, 11), dtype=np.float32)
    for i, (anchor, _, _) in enumerate(plans):
        current[i] = restore(envs[i].env, anchor['state'])
        start_x[i] = envs[i].unwrapped.data.qpos[0]
    active = np.arange(size)
    for t in range(horizon):
        if not len(active):
            break
        observations[active, t] = current[active]
        act, penalty = branch_actions(torch.from_numpy(current[active]), active, plans, t, window,
                                      continuation, actors, rewards, noises)
        actions[active, t], penalties[active, t] = act.numpy(), penalty
        for i in active:
            current[i], actual, term[i], trunc[i], info = envs[i].step(actions[i, t])
            x, z, tilt = envs[i].unwrapped.data.qpos[:3]
            physical[i, t] = (actual, info['reward_forward'], x, z, tilt)
            count[i] += 1
        active = active[~(term | trunc)[active]]
    valid = np.arange(horizon)[None] < count[:, None]
    traces = score_paths(rewards, observations, actions, valid, count)
    discount = gamma ** np.arange(horizon)
    rows = []
    for i, (anchor, candidate, repeat) in enumerate(plans):
        n = int(count[i])
        if n < horizon and not (term[i] or trunc[i]):
            raise ValueError('Short trajectory has no episode-end flag')
        w = min(n, window)
        data = physical[i, :n]
        row = dict(anchor=anchor['id'], reset_seed=anchor['seed'], stratum=anchor['stratum'],
                   window=window, continuation=continuation, candidate=candidate, repeat=repeat,
                   steps=n, terminated=bool(term[i]), truncated=bool(trunc[i]),
                   survive_window=n >= window and not (n == window and term[i]),
                   survive_horizon=n == horizon and not term[i],
                   displacement=float(data[-1, 2] - start_x[i]), true_return=float(data[:, 0].sum()),
                   true_discounted=float(discount[:n] @ data[:, 0]), forward_reward=float(data[:, 1].sum()),
                   late_height_p10=float(np.quantile(data[-20:, 3], .1)),
                   late_abs_torso_angle=float(np.abs(data[-20:, 4]).mean()),
                   window_saturation_fraction=float((np.abs(actions[i, :w]) > .99).any(1).mean()),
                   window_tail_fraction=float((np.abs(actions[i, :w]) >= .999).any(1).mean()),
                   full_shared_penalty=float(beta * (discount[:n] @ penalties[i, :n])))
        for name, trace in traces.items():
            short = discount[:w] @ trace[i, :w]
            full = float(discount[:n] @ trace[i, :n, 0])
            soft = full - row['full_shared_penalty']
            scores = dict(window=float(short[0]), full=full, full_shared_kl=soft,
                          window_mean_action=float(short[1]), window_half_residual=float((short[0] + short[1]) / 2),
                          window_gaussian_residual=float(short[1] + short[6]))
            scores.update({f'full_abs{-value}': float(soft + gamma**n * value * term[i]) for value in ABSORBING_VALUES})
            scores.update({f'window_{part}': float(short[2 + k]) for k, part in enumerate(COMPONENTS)})
            scores.update({f'window_residual_{part}': float(short[6 + k])
                           for k, part in enumerate(COMPONENTS[:3])})
            row.update({f'{name}_{key}': value for key, value in scores.items()})
        rows.append(row)
    return rows


def paired_rows(paths):
    groups = defaultdict(dict)
    for row in paths:
        key = (row['anchor'], row['window'], row['continuation'], row['repeat'])
        if row['candidate'] in groups[key]:
            raise ValueError(f'Duplicate candidate in {key}')
        groups[key][row['candidate']] = row
    for group in groups.values():
        if set(group) != set(CANDIDATES):
            raise ValueError('Incomplete paired comparison')
        for left, right in combinations(CANDIDATES, 2):
            a, b = group[left], group[right]
            d = b['displacement'] - a['displacement']
            if a['survive_horizon'] and b['survive_horizon']:
                status, winner = 'both_survive', int(np.sign(d)) if abs(d) >= GAP else 0
            elif a['survive_horizon'] and b['terminated']:
                status, winner = 'one_terminates', -1
            elif b['survive_horizon'] and a['terminated']:
                status, winner = 'one_terminates', 1
            else:
                status, winner = 'both_terminate' if a['terminated'] and b['terminated'] else 'censored', 0
            yield dict(**{k: a[k] for k in ('anchor', 'reset_seed', 'stratum', 'window', 'continuation', 'repeat')},
                       left=left, right=right, status=status, winner=winner,
                       both_complete_window=a['survive_window'] and b['survive_window'],
                       delta_displacement=d, delta_true_return=b['true_return'] - a['true_return'],
                       delta_late_height=b['late_height_p10'] - a['late_height_p10'],
                       delta_late_angle=b['late_abs_torso_angle'] - a['late_abs_torso_angle'],
                       delta_window_saturation=b['window_saturation_fraction'] - a['window_saturation_fraction'],
                       **{key: b[key] - a[key] for key in a if key.startswith(MODELS)})


def summarize(pairs):
    groups = defaultdict(list)
    for p in pairs:
        if not p['winner']:
            continue
        for stratum in ('all', p['stratum']):
            groups[p['window'], p['continuation'], p['status'], stratum, 'all', 'all'].append(p)
        groups[p['window'], p['continuation'], p['status'], 'all', p['left'], p['right']].append(p)
    rows = []
    for (window, continuation, status, stratum, left, right), group in groups.items():
        for model in MODELS:
            for metric in METRICS:
                eligible = [p for p in group if not metric.startswith('window') or p['both_complete_window']]
                if not eligible:
                    continue
                signed = np.array([p[f'{model}_{metric}'] * p['winner'] for p in eligible])
                agree = (signed > 1e-8) + .5 * (np.abs(signed) <= 1e-8)
                seeds = np.array([p['reset_seed'] for p in eligible])
                seed_means = [float(agree[seeds == s].mean()) for s in np.unique(seeds)]
                rows.append(dict(window=window, continuation=continuation, status=status, stratum=stratum,
                                 left=left, right=right, model=model, metric=metric, n=len(eligible),
                                 n_anchors=len({p['anchor'] for p in eligible}), seeds=len(seed_means),
                                 concordant=float(agree.sum()), agreement=float(agree.mean()),
                                 seed_mean_agreement=float(np.mean(seed_means))))
    return rows


def write_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    cfg, spec, actors, rewards, gamma, beta, records = load_inputs(args.audit)
    output = new_directory(args.output)
    env = make_bc_env(cfg)
    try:
        if environment_spec(cfg, env) != spec:
            raise ValueError('The installed environment differs from the recorded contract')
        restore_audit = check_restore(env.env)
    finally:
        env.close()
    anchors = anchors_from_policy(cfg, actors, range(FIRST_SEED, FIRST_SEED + args.seeds))
    check = check_maximizer(rewards, anchors)
    horizon = 15 if args.smoke else 100
    noises = {a['id']: torch.randn((horizon, args.repeats, 3), generator=torch.Generator()
                                  .manual_seed(130001 + 7919 * a['id'])) for a in anchors}
    digests = {key: module_digest(model) for key, model in {**actors, **rewards}.items()}
    paths = []
    for start in range(0, len(anchors), args.batch_anchors):
        plans = [(a, c, repeat) for a in anchors[start:start + args.batch_anchors] for c in CANDIDATES
                 for repeat in range(args.repeats)]
        envs = [make_bc_env(cfg) for _ in plans]
        try:
            for env in envs:
                env.reset(seed=FIRST_SEED)
            for window in WINDOWS:
                for tail in TAILS:
                    paths.extend(rollout(envs, plans, window, tail, actors, rewards, noises, horizon, gamma, beta))
        finally:
            for env in envs:
                env.close()
        print(f'Completed {min(start + args.batch_anchors, len(anchors))}/{len(anchors)} anchors', flush=True)
    if digests != {key: module_digest(model) for key, model in {**actors, **rewards}.items()}:
        raise ValueError('A frozen model changed during the probe')
    pairs = list(paired_rows(paths))
    write_rows(output / 'paths.csv', paths)
    write_rows(output / 'pairs.csv', pairs)
    write_rows(output / 'agreement.csv', summarize(pairs))
    write_json(output / 'anchors.json', [dict(a, state={
        key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in a['state'].items()
    }) for a in anchors])
    write_json(output / 'protocol.json', dict(script=input_record(__file__), audit=input_record(args.audit),
        inputs=records, runtime=runtime(), gamma=gamma, beta_raw=beta, smoke=args.smoke, horizon=horizon,
        seeds=args.seeds, repeats=args.repeats, frozen_model_digests=digests, windows=WINDOWS, candidates=CANDIDATES,
        continuation_policies=TAILS, displacement_gap=GAP, absorbing_continuations=ABSORBING_VALUES,
        restore=restore_audit, max_action=check, paths=len(paths), pairs=len(pairs)))
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, default=ROOT / 'artifacts/csil_reward_50k_audit_20261114/manifest.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, default=12)
    parser.add_argument('--repeats', type=int, default=4)
    parser.add_argument('--batch-anchors', type=int, default=4)
    parser.add_argument('--smoke', action='store_true', help='Keep the same branches but reduce the horizon to 15 steps')
    args = parser.parse_args()
    if min(args.seeds, args.repeats, args.batch_anchors) < 1:
        parser.error('Seeds, repeats and batch size must be positive')
    run(args)


if __name__ == '__main__':
    main()
