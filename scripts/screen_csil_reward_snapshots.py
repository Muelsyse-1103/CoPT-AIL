"""Screen frozen rewards with one BC training trajectory and matched offline rollouts."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from scipy.stats import rankdata, spearmanr
import torch

from csil_reference import experiment as engine
from csil_reference.models import build_actor
from module.coherent import CoherentReward
from reward_benchmark.common import input_record, new_directory, read_json, verify_inputs, write_json
from scripts import csil_experiment as shared
from scripts import diagnose_csil_same_state_windows as scout
from scripts.diagnose_csil_pbrl_preference_channels import auc_rank
from scripts.evaluate_bc_reward_correlation import load_preference_dataset, validate_preference_spec
from wrappers.fixed_bc_wrapper import make_bc_env, module_digest


ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (400, 800, 1200, 1600, *range(2500, 4001, 250))
STEP_LABELS = ('anchor', 'window', 'continuation', 'candidate', 'repeat')
TAIL_LABEL = 'bc4000_tail_half'
TAIL_THRESHOLD = -5.
TAIL_SLOPE = .5


class LowerTailReward(CoherentReward):
    """Only reduce the slope of the coherent reward below a fixed raw threshold."""

    def forward(self, obs, action):
        value = super().forward(obs, action)
        return torch.where(value < TAIL_THRESHOLD, TAIL_THRESHOLD + TAIL_SLOPE * (value - TAIL_THRESHOLD), value)


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay_bc(source, output):
    job = source / 'bc/plain/s0'
    protocol = read_json(job / 'protocol.json')
    cfg, spec, train, holdout, stats, settings, current = engine.prepare(OmegaConf.create(protocol['native']['protocol']['config']))
    if (current['signature'] != protocol['native']['signature'] or cfg.seed != 0 or protocol['l2'] != 0
            or cfg.bc.sampler != 'replacement' or cfg.agent.max_grad_norm is not None
            or len(train['dataset']) != 1000 or train['provenance']['episode_ids'] != [987] or not holdout):
        raise ValueError('Existing single-episode BC protocol changed')
    original = {row['step']: row['checkpoint'] for row in read_json(job / 'summary.json')['rows'] if row['step'] in BUDGETS}
    verify_inputs(original.values())
    shared.seed_all(int(cfg.seed))
    actor = build_actor(asdict(settings), stats)
    optimizer = torch.optim.Adam(actor.parameters(), lr=float(cfg.bc.learning_rate), betas=tuple(cfg.agent.actor_betas))
    sampler = engine.ReplacementBatches(len(train['dataset']), int(cfg.train.batch), int(cfg.seed))
    rewards, checkpoints, diagnostics = {}, {}, {}
    for step in range(1, max(BUDGETS) + 1):
        batch = shared.subset(train['tensors'], sampler.next())
        loss, _ = actor.supervised_loss(batch['obs'], batch['actions'])
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite BC loss at {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step not in BUDGETS:
            continue
        name = f'bc{step}'
        path = output / 'checkpoints' / f'bc_u{step}.pt'
        if step in original:
            path = Path(original[step]['path'])
            state, _, reward = engine.load_checkpoint(path)
            if module_digest(actor) != state['pretraining']['actor_after']:
                raise ValueError(f'BC replay differs at existing checkpoint {step}')
        else:
            if not path.exists():
                shared.torch_write(path, engine.export_checkpoint(actor, cfg, spec, train['provenance'], step, step))
            state, _, reward = engine.load_checkpoint(path)
            if module_digest(actor) != state['pretraining']['actor_after']:
                raise ValueError(f'Dense snapshot differs from the replayed trajectory at {step}')
        actor.eval()
        diagnostics[name] = dict(train=shared.density_metrics(actor, train['tensors']),
                                 holdout=shared.density_metrics(actor, holdout['tensors']))
        actor.train()
        rewards[name] = reward
        checkpoints[name] = input_record(path)
        print(f'{name}: holdout NLL {diagnostics[name]["holdout"]["nll"]:.3f}', flush=True)
    rewards[TAIL_LABEL] = LowerTailReward(rewards['bc4000'].actor)
    diagnostics[TAIL_LABEL] = diagnostics['bc4000']
    return spec, rewards, checkpoints, diagnostics, sorted(original)


def row_key(row, candidate=None):
    return tuple((str(candidate) if key == 'candidate' and candidate else str(row[key])) for key in STEP_LABELS)


def collect_batch(envs, plans, window, tail, actors, original_rewards, noise, horizon):
    count = len(plans)
    obs = np.array([scout.restore(env.env, anchor['state']) for env, (anchor, _, _) in zip(envs, plans, strict=True)],
                   dtype=np.float32)
    start = np.array([env.unwrapped.data.qpos[0] for env in envs])
    observations, actions = np.zeros((count, horizon, 11), np.float32), np.zeros((count, horizon, 3), np.float32)
    lengths, terminal, truncated = np.zeros(count, int), np.zeros(count, bool), np.zeros(count, bool)
    returns, positions = np.zeros(count), start.copy()
    active = np.arange(count)
    for step in range(horizon):
        if not len(active):
            break
        observations[active, step] = obs[active]
        acts, _ = scout.branch_actions(torch.from_numpy(obs[active]), active, plans, step, window, tail,
                                       actors, original_rewards, noise)
        actions[active, step] = acts.numpy()
        for i in active:
            obs[i], reward, terminal[i], truncated[i], _ = envs[i].step(actions[i, step])
            lengths[i] += 1
            returns[i] += reward
            positions[i] = envs[i].unwrapped.data.qpos[0]
        active = active[~(terminal | truncated)[active]]
    return observations, actions, lengths, terminal, truncated, returns, positions - start


@torch.inference_mode()
def replay_branches(audit, branch, output):
    protocol = read_json(branch / 'protocol.json')
    verify_inputs([protocol['script'], protocol['audit'], *protocol['inputs']])
    cfg, spec, actors, original, gamma, beta, _ = scout.load_inputs(audit)
    if gamma != protocol['gamma'] or beta != protocol['beta_raw'] or protocol['smoke']:
        raise ValueError('Expected the full fixed-branch protocol')
    anchors = read_json(branch / 'anchors.json')
    for a in anchors:
        a['state']['integration'] = np.asarray(a['state']['integration'], dtype=np.float64)
        a['state']['obs'] = np.asarray(a['state']['obs'], dtype=np.float64)
    paths = read_rows(branch / 'paths.csv')
    by_key = {row_key(row): (i, row) for i, row in enumerate(paths)}
    if len(by_key) != len(paths) or len(paths) != protocol['paths']:
        raise ValueError('Unexpected branch keys')
    lengths = np.array([int(row['steps']) for row in paths])
    offsets = np.r_[0, np.cumsum(lengths)]
    obs, acts = np.empty((offsets[-1], spec['obs_dim']), np.float32), np.empty((offsets[-1], len(spec['action_low'])), np.float32)
    repeats, horizon = protocol['repeats'], protocol['horizon']
    noise = {a['id']: torch.randn((horizon, repeats, len(spec['action_low'])), generator=torch.Generator()
                                 .manual_seed(130001 + 7919 * a['id'])) for a in anchors}
    visited = set()
    for start in range(0, len(anchors), 4):
        plans = [(a, c, repeat) for a in anchors[start:start + 4] for c in protocol['candidates'] for repeat in range(repeats)]
        envs = [make_bc_env(cfg) for _ in plans]
        try:
            for env in envs:
                env.reset(seed=scout.FIRST_SEED)
            for window in protocol['windows']:
                for tail in protocol['continuation_policies']:
                    x, u, n, term, trunc, reward, distance = collect_batch(
                        envs, plans, window, tail, actors, original, noise, horizon)
                    for j, (a, candidate, repeat) in enumerate(plans):
                        key = row_key(dict(anchor=a['id'], window=window, continuation=tail, candidate=candidate, repeat=repeat))
                        i, expected = by_key[key]
                        assert i not in visited and n[j] == lengths[i]
                        assert bool(term[j]) == (expected['terminated'] == 'True')
                        assert bool(trunc[j]) == (expected['truncated'] == 'True')
                        np.testing.assert_allclose((reward[j], distance[j]),
                            (float(expected['true_return']), float(expected['displacement'])), rtol=0, atol=1e-10)
                        obs[offsets[i]:offsets[i + 1]], acts[offsets[i]:offsets[i + 1]] = x[j, :n[j]], u[j, :n[j]]
                        visited.add(i)
        finally:
            for env in envs:
                env.close()
        print(f'Fixed branches replayed: {len(visited)}/{len(paths)}', flush=True)
    assert len(visited) == len(paths)
    np.savez_compressed(output / 'fixed_branch_observations_actions.npz', observations=obs, actions=acts, offsets=offsets)
    return paths, lengths, offsets, obs, acts, gamma


def cached_branches(branch, output):
    protocol = read_json(branch / 'protocol.json')
    verify_inputs([protocol['script'], protocol['audit'], *protocol['inputs']])
    paths = read_rows(branch / 'paths.csv')
    length = np.array([int(row['steps']) for row in paths])
    with np.load(output / 'fixed_branch_observations_actions.npz', allow_pickle=False) as data:
        obs, actions, offsets = (data[key] for key in ('observations', 'actions', 'offsets'))
    np.testing.assert_array_equal(offsets, np.r_[0, np.cumsum(length)])
    assert obs.shape == (offsets[-1], 11) and actions.shape == (offsets[-1], 3)
    return paths, length, offsets, obs, actions, protocol['gamma']


@torch.inference_mode()
def score_steps(reward, obs, actions):
    x, u = [torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32)) for value in (obs, actions)]
    result = np.concatenate([reward(a, b).flatten().numpy() for a, b in zip(x.split(4096), u.split(4096), strict=True)])
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite frozen reward')
    return result.astype(np.float64)


def pair_summary(delta, label, distance, seeds):
    signed = delta * label
    credit = (signed > 1e-8) + .5 * (np.abs(signed) <= 1e-8)
    anchor_credit = np.array([float(credit[seeds == s].mean()) for s in np.unique(seeds)])
    regret = (1 - credit) * np.abs(distance)
    return dict(pairs=len(label), reset_seeds=len(anchor_credit), seed_mean_agreement=float(anchor_credit.mean()),
                mean_forward_regret_m=float(np.mean([regret[seeds == s].mean() for s in np.unique(seeds)])))


def branch_summaries(branch, observations, models, output):
    paths, lengths, offsets, obs, actions, gamma = observations
    path_index = {row_key(row): i for i, row in enumerate(paths)}
    pairs = read_rows(branch / 'pairs.csv')
    left, right = [np.array([path_index[row_key(row, row[key])] for row in pairs]) for key in ('left', 'right')]
    displacement = np.array([float(row['delta_displacement']) for row in pairs])
    seeds = np.array([int(row['reset_seed']) for row in pairs])
    both = np.array([row['status'] == 'both_survive' for row in pairs])
    terminal = np.array([row['status'] == 'one_terminates' for row in pairs])
    nongreedy = np.array([all(not row[key].startswith('max_') for key in ('left', 'right')) for row in pairs])
    survival = np.array([int(row['winner']) for row in pairs])
    time = np.arange(len(obs)) - np.repeat(offsets[:-1], lengths)
    prefix = time < np.repeat(np.array([int(row['window']) for row in paths]), lengths)
    discount = gamma ** time
    penalty = np.array([float(row['full_shared_penalty']) for row in paths])
    summary, path_scores, reproduction = {}, [], {}
    for name, model in models.items():
        running = score_steps(model, obs, actions) * discount
        window = np.add.reduceat(running * prefix, offsets[:-1])
        full = np.add.reduceat(running, offsets[:-1]) - penalty
        if name in scout.MODELS:
            reproduction[name] = {}
            for field, actual in (('window', window), ('full_shared_kl', full)):
                expected = np.array([float(row[f'{name}_{field}']) for row in paths])
                # A different CPU batch layout changes float32 log densities at the last few bits.
                np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=3e-6)
                reproduction[name][field] = float(np.max(np.abs(actual - expected)))
        path_scores.extend(dict(candidate_reward=name, **{k: row[k] for k in STEP_LABELS}, short=float(a),
                                full_shared_kl=float(b)) for row, a, b in zip(paths, window, full, strict=True))
        report = {}
        for label, scope in (('policies_only', nongreedy), ('with_greedy', np.ones_like(nongreedy))):
            survives = both & scope & (np.abs(displacement) >= scout.GAP)
            dies = terminal & scope
            report[label] = {key: pair_summary((value[right] - value[left])[survives], np.sign(displacement[survives]),
                             displacement[survives], seeds[survives]) for key, value in (('short', window), ('full', full))}
            report[label]['single_terminal'] = pair_summary((full[right] - full[left])[dies], survival[dies],
                                                             np.zeros(dies.sum()), seeds[dies])
        summary[name] = report
    write_rows(output / 'branch_scores.csv', path_scores)
    return summary, reproduction


def distribution(values):
    return dict(n=len(values), mean=float(np.mean(values)), p01=float(np.quantile(values, .01)),
                negative=float(np.mean(values < 0)), below_minus_five=float(np.mean(values < TAIL_THRESHOLD)))


def eval_online_archive(audit, models):
    manifest = read_json(audit)
    files = [row for row in manifest['outputs'] if Path(row['path']).name in ('rollouts.npz', 'episodes.csv')]
    verify_inputs(files)
    rows = read_rows(audit.parent / 'episodes.csv')
    with np.load(audit.parent / 'rollouts.npz', allow_pickle=False) as data:
        obs, actions, offsets, distance = (data[k] for k in ('obs', 'actions', 'offsets', 'distance'))
        original = {model: data[model] for model in scout.MODELS}
    lengths = np.diff(offsets)
    assert np.array_equal(lengths, [int(row['n']) for row in rows])
    true_forward = np.array([float(row['forward']) for row in rows])
    upper_quartile = np.repeat(true_forward >= np.quantile(true_forward, .75), lengths)
    peak = np.repeat([row['arm'] == 'bc4000' and row['seed'] == '1' and row['step'] == '40000' for row in rows], lengths)
    out = {}
    for name, reward in models.items():
        value = score_steps(reward, obs, actions)
        if name in original:
            np.testing.assert_allclose(value, original[name], atol=1e-4, rtol=3e-6)
        episode_reward = np.add.reduceat(value, offsets[:-1]) / lengths
        by_snapshot = defaultdict(list)
        for row, v, forward in zip(rows, episode_reward, true_forward, strict=True):
            by_snapshot[row['arm'], row['seed'], row['step']].append((v, forward))
        rho = {}
        for arm in scout.MODELS:
            points = [np.mean(seq, axis=0) for key, seq in by_snapshot.items() if key[0] == arm]
            rho[arm] = float(spearmanr(np.asarray(points)[:, 0], np.asarray(points)[:, 1]).statistic)
        out[name] = dict(high_forward=distribution(value[upper_quartile]), peak_4000=distribution(value[peak]),
                         far=distribution(value[distance > manifest['threshold']]), snapshot_rho_forward=rho)
    return out


def human_auc(spec, models):
    summary = {name: {} for name in models}
    for kind, size in (('medium-replay', 500), ('medium-expert', 100)):
        path = ROOT / 'datasets/preference_transformer' / f'hopper-{kind}-v2' / f'num{size}_human_train.npz'
        data = load_preference_dataset(path)
        validate_preference_spec(data, spec)
        plausible = data['label'] != .5
        for label, reward in models.items():
            a, b = [score_steps(reward, data[f'obs_{i}'].reshape(-1, spec['obs_dim']),
                                data[f'action_{i}'].reshape(-1, len(spec['action_low']))).reshape(size, -1).sum(1) for i in (1, 2)]
            summary[label][kind] = float(auc_rank(data['label'][plausible] == 1, (b - a)[plausible][None, :])[0])
    return summary


def run(args):
    output = args.output.resolve() if args.reuse_branches else new_directory(args.output)
    if args.reuse_branches and (output / 'results.json').exists():
        raise FileExistsError('Completed result already exists')
    (output / 'checkpoints').mkdir(exist_ok=True)
    spec, models, ckpts, diagnostics, matches = replay_bc(args.bc_run, output)
    observations = (cached_branches(args.branch, output) if args.reuse_branches
                    else replay_branches(args.audit, args.branch, output))
    branches, reproduction = branch_summaries(args.branch, observations, models, output)
    online = eval_online_archive(args.audit, models)
    human = human_auc(spec, models)
    for model in scout.MODELS:
        prior = read_json(ROOT / 'artifacts/csil_pbrl_preference_channels_20261115/results.json')['datasets']
        fixed = read_json(args.branch / 'summary.json')['comparisons']
        for kind in ('medium-replay', 'medium-expert'):
            original = prior[kind.replace('-', '_')]['splits']['full']['results'][f'{model}/undiscounted/A_logged']['auc']
            np.testing.assert_allclose(human[model][kind], original, atol=1e-12, rtol=0)
        for metric, key in (('short', 'window'), ('full', 'full_shared_kl')):
            expected = fixed['both_survive']['excluding_greedy'][model][key]['seed_mean']
            np.testing.assert_allclose(branches[model]['policies_only'][metric]['seed_mean_agreement'], expected,
                                       atol=1e-12, rtol=0)
    rows = []
    for name in models:
        b = branches[name]['policies_only']
        rows.append(dict(model=name, holdout_nll=diagnostics[name]['holdout']['nll'],
            short_agreement=b['short']['seed_mean_agreement'], short_regret_m=b['short']['mean_forward_regret_m'],
            full_agreement=b['full']['seed_mean_agreement'], full_regret_m=b['full']['mean_forward_regret_m'],
            single_terminal=b['single_terminal']['seed_mean_agreement'], high_reward_p01=online[name]['high_forward']['p01'],
            peak_reward_mean=online[name]['peak_4000']['mean'], peak_reward_p01=online[name]['peak_4000']['p01'],
            **{f'auc_{key}': value for key, value in human[name].items()}))
    write_rows(output / 'screen.csv', rows)
    recipe = dict(base=ckpts['bc4000'], threshold_raw=TAIL_THRESHOLD, slope_below_threshold=TAIL_SLOPE,
                  implementation='scripts.screen_csil_reward_snapshots.LowerTailReward',
                  unchanged_roles=('actor initialization', 'KL reference'))
    write_json(output / 'tail_recipe.json', recipe)
    write_json(output / 'results.json', dict(episode=987, bc_seed=0, bc_steps=BUDGETS, bc_checkpoints=ckpts,
        bitwise_original_matches=matches, branch_reproduction_max_abs_error=reproduction,
        bc_diagnostics=diagnostics, branch_metrics=branches, archived_online=online,
        human_auc=human, tail_recipe=recipe, source=dict(audit=input_record(args.audit),
        branch_protocol=input_record(args.branch / 'protocol.json'), branch_paths=input_record(args.branch / 'paths.csv'),
        branch_pairs=input_record(args.branch / 'pairs.csv'), branch_anchors=input_record(args.branch / 'anchors.json'),
        branch_archive=input_record(output / 'fixed_branch_observations_actions.npz'),
        script=input_record(__file__))))
    print(output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bc-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit', type=Path, default=ROOT / 'artifacts/csil_reward_50k_audit_20261114/manifest.json')
    parser.add_argument('--branch', type=Path, default=ROOT / 'artifacts/csil_same_state_windows_20261115')
    parser.add_argument('--reuse-branches', action='store_true', help='Reuse the checked trajectory cache after an interrupted scoring run')
    run(parser.parse_args())
