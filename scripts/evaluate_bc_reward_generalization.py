"""Frozen BC reward evaluation: D4RL returns, Minari episodes, preference pairs.

No optimizer, policy rollout, reward calibration, or automatic checkpoint selection.
The protocol is written before scoring; existing output directories are preserved.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
from omegaconf import OmegaConf
import torch

from dataset.bc_dataset import file_digest
from scripts.evaluate_bc_reward_correlation import (
    action_bounds, correlation, load_native_reward, load_preference_dataset,
    segment_arrays, validate_preference_spec,
)
from scripts.evaluate_bc_true_reward import choose_splits, metric, read_episodes, verify_metadata
from scripts.bc_reward_source_diagnostics import (
    compare_action_variants, gap_diagnostics, match_preferences, read_replay,
)
from wrappers.fixed_bc_wrapper import assert_frozen, module_digest, reward_transform

FORMAT = 'bc-reward-generalization-v2'
SOURCE_FILES = [
    'scripts/evaluate_bc_reward_generalization.py', 'scripts/evaluate_bc_reward_correlation.py',
    'scripts/evaluate_bc_true_reward.py', 'train_fixed_bc.py', 'agent/bc.py',
    'module/rot.py', 'module/discriminator.py', 'wrappers/fixed_bc_wrapper.py',
    'scripts/bc_reward_source_diagnostics.py',
]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, rows):
    if rows:
        with Path(path).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def named_paths(items):
    result = {}
    for item in items:
        if '=' not in item:
            raise ValueError('Use label=/path/to/file')
        label, path = item.split('=', 1)
        if not re.fullmatch(r'[A-Za-z0-9_-]+', label) or label in result:
            raise ValueError('Labels must be unique simple names')
        result[label] = Path(path).resolve()
        if not result[label].is_file():
            raise FileNotFoundError(result[label])
    return result


def discover_checkpoints(run, condition, seeds, updates):
    """Resolve copied runs through relative suffixes, verifying original receipts."""
    run = Path(run).resolve()
    with (run/'summary.csv').open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for seed in seeds:
        for update in updates:
            matches = [r for r in rows if r['condition'] == condition
                       and int(r['seed']) == seed and int(r['updates']) == update]
            if len(matches) != 1:
                raise ValueError(f'Expected one receipt for {condition}/s{seed}/u{update}')
            row = matches[0]
            suffix = Path(row['checkpoint'].replace('\\', '/')).parts
            marker = (condition, f'standardized_s{seed}', 'snapshots', f'u{update}')
            positions = [i for i in range(len(suffix)-len(marker)+1)
                         if tuple(suffix[i:i+len(marker)]) == marker]
            if len(positions) != 1:
                raise ValueError('Unrecognized checkpoint receipt path')
            path = run.joinpath(*suffix[positions[0]:]).resolve()
            if not path.is_relative_to(run) or file_digest(path) != row['checkpoint_sha256']:
                raise ValueError('Checkpoint path/hash differs from run receipt')
            result[f'{condition}_s{seed}_u{update}'] = path
    return result


def load_d4rl(path, env_id, spec):
    """Flat replay -> boundary-aware episodes; incomplete ends stay diagnostic only."""
    path = Path(path)
    keys = ('observations', 'actions', 'rewards', 'terminals', 'timeouts', 'next_observations')
    if path.suffix.lower() in ('.h5', '.hdf5'):
        with h5py.File(path, 'r') as archive:
            data = {k: archive[k][()] for k in keys if k in archive}
    elif path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as archive:
            data = {k: archive[k] for k in keys if k in archive}
    else:
        raise ValueError('D4RL input must be flat HDF5 or NPZ')
    if not {'observations', 'actions', 'rewards'} <= data.keys():
        raise ValueError('D4RL input requires observations/actions/rewards, not preference labels')
    n = len(data['rewards'])
    segment_arrays(data, 'flat replay', spec)
    flags = []
    for key in ('terminals', 'timeouts'):
        value = np.asarray(data.get(key, np.zeros(n))).reshape(-1)
        if len(value) != n or not np.isin(value, [0, 1]).all():
            raise ValueError('D4RL boundaries must be binary and aligned')
        flags.append(value.astype(bool))
    term, timeout = flags
    discontinuity = np.zeros(n, dtype=bool)
    if 'next_observations' in data:
        nxt = np.asarray(data['next_observations'])
        if nxt.shape != data['observations'].shape or not np.isfinite(nxt).all():
            raise ValueError('Invalid next_observations')
        discontinuity[:-1] = ~np.isclose(nxt[:-1], data['observations'][1:], atol=1e-5, rtol=1e-5).all(axis=1)
    ended = term | timeout
    cuts = ended | discontinuity
    cuts[-1] = True
    episodes, start, start_known = [], 0, False
    for number, end in enumerate(np.flatnonzero(cuts)):
        complete = bool(start_known and ended[end])
        episodes.append(dict(observations=data['observations'][start:end+1],
            actions=data['actions'][start:end+1], rewards=data['rewards'][start:end+1],
            group='d4rl', episode_id=number, episode_key=f'd4rl:{number}',
            complete=complete, boundary_reason='terminated' if term[end] else
                'timeout' if timeout[end] else 'discontinuity' if discontinuity[end] else 'file_tail'))
        # The first replay episode may start midway through an episode.
        start_known = bool(ended[end])
        start = end+1
    manifest = dict(path=str(path.resolve()), sha256=file_digest(path), source_env=env_id,
        compatibility='cross_version_diagnostic' if env_id != spec['env_id'] else 'declared_same_environment',
        semantics_verified=False, transitions=n, episodes=len(episodes),
        complete_episodes=sum(e['complete'] for e in episodes),
        incomplete_episodes=sum(not e['complete'] for e in episodes),
        first_episode_start='unknown; conservatively excluded from complete-episode metrics',
        boundary_fields=[k for k in ('terminals', 'timeouts', 'next_observations') if k in data])
    return episodes, manifest


def segment_hash(obs, actions):
    digest = hashlib.sha256()
    for array in (obs, actions):
        value = np.ascontiguousarray(array, dtype='<f4')
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def prepare_preferences(paths, spec):
    """Deduplicate pairs independent of orientation; bootstrap shared-segment groups."""
    records, seen, inputs, duplicates = [], {}, [], 0
    arrays = {k: [] for k in ('obs_1', 'obs_2', 'action_1', 'action_2', 'label')}
    parent = {}

    def find(key):
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = find(parent[key])
        return parent[key]

    for path in paths:
        data = load_preference_dataset(path)
        validate_preference_spec(data, spec)
        inputs.append(dict(path=str(Path(path).resolve()), sha256=file_digest(path), pairs=len(data['label'])))
        for i, label in enumerate(data['label']):
            left = segment_hash(data['obs_1'][i], data['action_1'][i])
            right = segment_hash(data['obs_2'][i], data['action_2'][i])
            key = tuple(sorted((left, right)))
            canonical = float(label if left <= right else 1-label)
            if key in seen:
                if seen[key] != canonical:
                    raise ValueError('Conflicting labels for a duplicate preference pair')
                duplicates += 1
                continue
            seen[key] = canonical
            parent[find(right)] = find(left)
            for name in arrays:
                arrays[name].append(data[name][i])
            records.append(dict(source_file=str(Path(path).resolve()), source_index=i,
                                segment1_sha256=left, segment2_sha256=right))
    if not records:
        raise ValueError('No preference pairs')
    data = {k: np.stack(v) for k, v in arrays.items()}
    components = {}
    for row in records:
        root = find(row['segment1_sha256'])
        components.setdefault(root, len(components))
        row['component'] = components[root]
    return data, records, dict(inputs=inputs, raw_pairs=sum(x['pairs'] for x in inputs),
        unique_pairs=len(records), removed_duplicate_pairs=duplicates, components=len(components),
        bootstrap_unit='connected groups sharing exact float32 state/action segments',
        trajectory_independence_verified=False,
        limitation='Original trajectory IDs and partially overlapping windows are unknown; public development benchmark.')


def predict_scores(obs, actions, reward, spec, batch_size, transform):
    low, high = action_bounds(spec)
    unit = np.clip(2*(actions-low)/(high-low)-1, -1, 1).astype(np.float32)
    flat_obs = np.asarray(obs, dtype=np.float32).reshape(-1, spec['obs_dim'])
    flat_actions = unit.reshape(-1, len(low))
    device = next(reward.parameters()).device
    values = []
    with torch.inference_mode():
        for start in range(0, len(flat_obs), batch_size):
            scores = reward(torch.as_tensor(flat_obs[start:start+batch_size], device=device),
                            torch.as_tensor(flat_actions[start:start+batch_size], device=device))
            values.append(scores.flatten().cpu().numpy())
    raw = np.concatenate(values).astype(np.float64).reshape(obs.shape[:-1])
    learned = np.asarray(transform(raw), dtype=np.float64)
    if learned.ndim == 0:
        learned = np.full(raw.shape, learned.item())
    if not np.isfinite(raw).all() or not np.isfinite(learned).all():
        raise FloatingPointError('Nonfinite frozen BC scores')
    return raw, learned


def sums(true, score, gamma):
    discount = np.power(gamma, np.arange(len(true)))
    return dict(true_return=float(np.sum(true)), predicted_return=float(np.sum(score)),
        true_mean=float(np.mean(true)), predicted_mean=float(np.mean(score)),
        true_discounted_return=float(true@discount), predicted_discounted_return=float(score@discount))


def score_trajectories(episodes, reward, spec, batch_size, length, gamma, transform):
    er, wr, raw_arrays = [], [], {}
    for ep in episodes:
        obs, actions, true = segment_arrays(ep, ep['episode_key'], spec)
        density, score = predict_scores(obs, actions, reward, spec, batch_size, transform)
        identity = {k: ep[k] for k in ('group', 'episode_id', 'episode_key')}
        er.append(dict(identity, complete=ep.get('complete', True), boundary_reason=ep.get('boundary_reason', 'minari'),
                       length=len(true), **sums(true, score, gamma)))
        for start in range(0, len(true)-length+1, length):
            end = start+length
            wr.append(dict(identity, start=start, length=length, **sums(true[start:end], score[start:end], gamma)))
        raw_arrays[ep['episode_key']+':raw_density_reward'] = density
        raw_arrays[ep['episode_key']+':learning_reward'] = score
        raw_arrays[ep['episode_key']+':true_reward'] = true
    return er, wr, raw_arrays


def summarize_trajectories(er, wr, bootstrap, seed):
    complete = [r for r in er if r['complete']]
    result = dict(episodes=len(er), complete_episodes=len(complete), incomplete_episodes=len(er)-len(complete),
        full_return=metric(complete, bootstrap, seed),
        all_segments_diagnostic=metric(er, bootstrap, seed),
        windows=metric(wr, bootstrap, seed),
        prefixes=metric([r for r in wr if r['start'] == 0], bootstrap, seed),
        episode_mean=metric(complete, bootstrap, seed, 'true_mean', 'predicted_mean'),
        discounted_return=metric(complete, bootstrap, seed, 'true_discounted_return', 'predicted_discounted_return'),
        length_vs_true_return=correlation([r['length'] for r in complete], [r['true_return'] for r in complete]),
        length_vs_predicted_return=correlation([r['length'] for r in complete], [r['predicted_return'] for r in complete]),
        groups={}, strata={})
    for group in sorted({r['group'] for r in er}):
        rows = [r for r in complete if r['group'] == group]
        result['groups'][group] = metric(rows, bootstrap, seed)
        result['groups'][group]['windows'] = metric([r for r in wr if r['group'] == group], bootstrap, seed)
        result['groups'][group]['prefixes'] = metric([r for r in wr if r['group'] == group and r['start'] == 0], bootstrap, seed)
    # Within fixed length and return bins: overall correlation alone is insufficient.
    for name, key, edges in [('length', 'length', [0, 30, 100, 300, 600, np.inf]),
                             ('return', 'true_return', [-np.inf, 0, 1000, 2000, 3000, 4000, np.inf])]:
        result['strata'][name] = []
        for left, right in zip(edges[:-1], edges[1:]):
            rows = [r for r in complete if left <= r[key] < right]
            result['strata'][name].append(dict(lower=str(left), upper=str(right), **metric(rows, 0, seed)))
    return result


def preference_metrics(labels, margins):
    labels, margins = np.asarray(labels), np.asarray(margins)
    eligible = labels != .5
    y, m = labels[eligible], margins[eligible]
    correct = ((m > 0) == (y == 1)).astype(float)
    correct[m == 0] = .5
    recalls = [float(correct[y == cls].mean()) if np.any(y == cls) else None for cls in (0, 1)]
    return dict(pairs=len(labels), labeled_pairs=len(y), label_ties=int((~eligible).sum()),
        accuracy=float(correct.mean()) if len(y) else None,
        balanced_accuracy=float(np.mean(recalls)) if all(x is not None for x in recalls) else None,
        majority_baseline=float(max(np.mean(y == 0), np.mean(y == 1))) if len(y) else None,
        always_segment1_accuracy=float(np.mean(y == 0)) if len(y) else None,
        always_segment2_accuracy=float(np.mean(y == 1)) if len(y) else None,
        model_tie_rate=float(np.mean(m == 0)) if len(y) else None,
        confusion={f'true_{cls}_pred_{pred}': int(np.sum((y == cls) & (np.sign(m) == sign)))
                   for cls in (0, 1) for pred, sign in [('0', -1), ('tie', 0), ('1', 1)]})


def score_preferences(data, records, reward, spec, batch_size, gamma, transform, bootstrap, seed):
    scores = [predict_scores(data[f'obs_{i}'], data[f'action_{i}'], reward, spec, batch_size, transform)
              for i in (1, 2)]
    discount = gamma**np.arange(data['obs_1'].shape[1])
    first, second = [pair[1].sum(axis=1) for pair in scores]
    discounted = scores[1][1]@discount - scores[0][1]@discount
    margins, labels = second-first, data['label']
    summary = preference_metrics(labels, margins)
    summary['discounted'] = preference_metrics(labels, discounted)
    summary['ci95'] = None
    groups = [np.flatnonzero(np.asarray([r['component'] for r in records]) == c)
              for c in sorted({r['component'] for r in records})]
    if bootstrap and len(groups) >= 2:
        rng, estimates = np.random.default_rng(seed), {'accuracy': [], 'balanced_accuracy': []}
        for _ in range(bootstrap):
            indices = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
            stats = preference_metrics(labels[indices], margins[indices])
            for key in estimates:
                if stats[key] is not None:
                    estimates[key].append(stats[key])
        summary['ci95'] = {k: np.quantile(v, [.025, .975]).tolist()
                           if len(v) >= max(20, .8*bootstrap) else None for k, v in estimates.items()}
    rows = [dict(pair_id=i, **record, label_segment2=float(labels[i]),
                 predicted_return_1=float(first[i]), predicted_return_2=float(second[i]),
                 margin_2_minus_1=float(margins[i]), discounted_margin=float(discounted[i]))
            for i, record in enumerate(records)]
    arrays = {f'{kind}_{side}': scores[side-1][column] for side in (1, 2)
              for kind, column in [('raw_density_reward', 0), ('learning_reward', 1)]}
    return rows, summary, arrays


def prepare_minari(args, states, spec):
    """Exclude training/demo diagnostics by original Minari source episode IDs."""
    paths = named_paths(args.minari)
    if not paths:
        return {}, {}
    if args.expert is None:
        raise ValueError('--minari requires the exact --expert training NPZ')
    expected = file_digest(args.expert)
    excluded, training_ids = {}, set()
    for state in states.values():
        prov = state['pretraining']['provenance']
        if prov['sha256'] != expected:
            raise ValueError('The supplied training NPZ differs from checkpoint provenance')
        training_ids.update(map(int, prov['episode_ids']))
    with np.load(args.expert, allow_pickle=False) as z:
        source = json.loads(str(z['metadata_json'].item()))['source_dataset']
    excluded[source] = training_ids
    for path in args.exclude_npz:
        with np.load(path, allow_pickle=False) as z:
            metadata = json.loads(str(z['metadata_json'].item()))
            excluded.setdefault(metadata['source_dataset'], set()).update(map(int, np.unique(z['episode_id'])))
    fixed_plan = json.loads(args.minari_plan.read_text(encoding='utf-8')) if args.minari_plan else None
    if fixed_plan is not None and fixed_plan.get('format') != 'bc-minari-fixed-dev-v1':
        raise ValueError('Unknown fixed Minari plan format')
    manifests = {}
    for index, (group, path) in enumerate(paths.items()):
        metadata_path = path.parent/'metadata.json'
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        verify_metadata(metadata, spec)
        with h5py.File(path, 'r') as archive:
            ids = [int(k.removeprefix('episode_')) for k in archive if k.startswith('episode_')]
        blocked = set(excluded.get(metadata['dataset_id'], []))
        if fixed_plan is None:
            split = choose_splits(ids, blocked, args.episodes_per_group, args.reserve_per_group, args.seed+index)
            split_mode = 'seeded_new_development_split'
        else:
            matches = [v for v in fixed_plan['groups'].values() if v['dataset_id'] == metadata['dataset_id']]
            if len(matches) != 1:
                raise ValueError('Fixed plan must identify each Minari source exactly once')
            chosen = matches[0]
            if file_digest(path) != chosen['sha256']:
                raise ValueError('Minari corpus hash differs from fixed trajectory-ID plan')
            evaluation = list(map(int, chosen['evaluation']))
            reserved = list(map(int, chosen['reserved']))
            if (not evaluation or len(set(evaluation)) != len(evaluation)
                    or len(set(reserved)) != len(reserved) or set(evaluation) & set(reserved)
                    or set(evaluation) & blocked or not (set(evaluation) | set(reserved)) <= set(ids)):
                raise ValueError('Fixed Minari plan overlaps training/excluded/reserved IDs or contains invalid IDs')
            split = dict(evaluation=evaluation, reserved=reserved, excluded=sorted(blocked))
            split_mode = 'fixed_existing_development_ids; reserved IDs not loaded'
        manifests[group] = dict(path=str(path), sha256=file_digest(path),
            metadata_sha256=file_digest(metadata_path), source_env=spec['env_id'],
            dataset_id=metadata['dataset_id'], compatibility='matching_minari_environment', split=split,
            split_mode=split_mode)
    return paths, manifests


def plot_trajectories(directory, label, er, wr, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    for ax, rows, name, stats in zip(axes,
            ([r for r in er if r['complete']], wr, [r for r in er if r['complete']]),
            ('Complete episodes', 'Non-overlapping windows', 'Length diagnostic'),
            (summary['full_return'], summary['windows'], summary['length_vs_predicted_return'])):
        for i, group in enumerate(sorted({r['group'] for r in rows})):
            part = [r for r in rows if r['group'] == group]
            ax.scatter([r['length'] if name == 'Length diagnostic' else r['true_return'] for r in part],
                       [r['predicted_return'] for r in part], s=15, alpha=.6,
                       color=['#0072B2', '#D55E00', '#009E73'][i % 3], label=group)
        r, rho = ['undefined' if stats[k] is None else f'{stats[k]:.3f}' for k in ('pearson', 'spearman')]
        ax.set(title=f"{name} (n={len(rows)})\nr={r}; rho={rho}",
               xlabel='Steps' if name == 'Length diagnostic' else 'Recorded environment reward sum',
               ylabel='Frozen BC learning reward sum')
        if rows:
            ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle(label)
    fig.savefig(directory/'correlation.png', dpi=160)
    fig.savefig(directory/'correlation.svg')
    plt.close(fig)


def plot_preference_diagnostics(target, label, kind, supplied, original, summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for offset, name, rows, color in [(-.18, 'supplied', supplied, '#0072B2'),
                                     (.18, 'original', original, '#D55E00')]:
        suffix = '_original' if name == 'original' else ''
        strata = summaries[f'preference_{kind}{suffix}']['gap_strata']
        values = [np.nan if s['balanced_accuracy'] is None else s['balanced_accuracy'] for s in strata]
        axes[0].bar(np.arange(len(strata))+offset, values, width=.36, label=name, color=color)
        axes[1].scatter([r['true_return_gap'] for r in rows], [r['margin_2_minus_1'] for r in rows],
                        s=12, alpha=.45, label=name, color=color)
    names = [f"{s['lower']:g}-"+(f"{s['upper']:g}" if s['upper'] is not None else 'inf') for s in strata]
    axes[0].set(xticks=np.arange(len(names)), xticklabels=names, ylim=(0, 1),
                xlabel='Absolute recorded return gap (100-step segments)', ylabel='Balanced preference accuracy')
    axes[0].axhline(.5, color='gray', linestyle='--', linewidth=1)
    axes[1].set(xlabel='Recorded return gap: segment 2 - segment 1', ylabel='Frozen learning reward margin')
    axes[1].axhline(0, color='gray', linewidth=.7)
    axes[1].axvline(0, color='gray', linewidth=.7)
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.15)
    fig.suptitle(f'{label} | {kind} labels | same states, two action representations')
    fig.savefig(target/f'{kind}_action_diagnostics.png', dpi=160)
    fig.savefig(target/f'{kind}_action_diagnostics.svg')
    plt.close(fig)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    models = p.add_mutually_exclusive_group(required=True)
    models.add_argument('--checkpoint', action='append', default=[], help='label=bc.pt; repeatable')
    models.add_argument('--objective-run', type=Path, help='Resolve the six existing B1 snapshots from summary.csv')
    p.add_argument('--condition', default='B1', choices=['B0', 'B1', 'B2', 'B3', 'B4'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--updates', nargs='+', type=int, default=[400, 4000])
    p.add_argument('--primary', help='Fixed before scoring; default B1_s0_u400 or first explicit model')
    p.add_argument('--d4rl', type=Path)
    p.add_argument('--d4rl-env-id', default='hopper-medium-replay-v2')
    p.add_argument('--script-preferences', type=Path, action='append', default=[])
    p.add_argument('--human-preferences', type=Path, action='append', default=[])
    p.add_argument('--preference-replay', type=Path, help='Match all preference segments to this original D4RL replay')
    p.add_argument('--source-action-clip', type=float, default=.999)
    p.add_argument('--gap-bins', type=float, nargs='+', default=[36., 79., 129.])
    p.add_argument('--minari', action='append', default=[], help='group=.../main_data.hdf5; repeatable')
    p.add_argument('--expert', type=Path)
    p.add_argument('--exclude-npz', type=Path, action='append', default=[])
    p.add_argument('--minari-plan', type=Path, help='Fixed development/reserved episode IDs and exact corpus hashes')
    p.add_argument('--episodes-per-group', type=int, default=40)
    p.add_argument('--reserve-per-group', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=1024)
    p.add_argument('--window-length', type=int, default=100)
    p.add_argument('--gamma', type=float, default=.99)
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--seed', type=int, default=20261031)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='cpu')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--resume', action='store_true', help='Reuse verified complete model evaluations under the same protocol')
    p.add_argument('--no-plots', action='store_true')
    p.add_argument('--output', required=True, type=Path)
    return p


def paired_changes(table, checkpoint_info):
    """Match training seed/settings, then report later-minus-earlier metric changes."""
    grouped = {}
    for row in table:
        if row['value'] is None:
            continue
        info = checkpoint_info[row['model']]
        signature = json.dumps(dict(settings=info['training_settings'],
            provenance=info['training_provenance'], architecture=info['architecture'],
            distribution=info['distribution'], observation=info['observation'],
            transform=info['reward_transform'], reward_prior=info.get('reward_prior', 'none'),
            density_training=info.get('density_training'), coherent_settings=info.get('coherent_settings'),
            training_stage=info.get('training_stage', 'bc')), sort_keys=True)
        key = (signature, info['seed'], row['dataset'], row['metric'])
        grouped.setdefault(key, []).append((info['updates'], row['model'], row['value']))
    pairs = []
    for (_, seed, dataset, name), values in grouped.items():
        values.sort()
        if len(values) < 2 or values[0][0] == values[-1][0]:
            continue
        early, late = values[0], values[-1]
        pairs.append(dict(seed=seed, dataset=dataset, metric=name, early_model=early[1],
            late_model=late[1], early_updates=early[0], late_updates=late[0],
            early_value=early[2], late_value=late[2], change=late[2]-early[2]))
    return pairs


def run(args):
    if min(args.batch_size, args.window_length, args.threads) < 1 or args.bootstrap < 0 or not 0 <= args.gamma <= 1:
        raise ValueError('Invalid batch/window/thread/bootstrap/gamma settings')
    if not (args.d4rl or args.minari or args.script_preferences or args.human_preferences):
        raise ValueError('Provide at least one evaluation dataset')
    if args.preference_replay and not (args.script_preferences or args.human_preferences):
        raise ValueError('--preference-replay requires preference inputs')
    if args.minari_plan and not args.minari:
        raise ValueError('--minari-plan requires --minari sources')
    if (not args.gap_bins or any(not np.isfinite(x) or x <= 0 for x in args.gap_bins)
            or sorted(set(args.gap_bins)) != args.gap_bins):
        raise ValueError('Gap boundaries must be finite positive strictly increasing values')
    if args.output.exists() and not args.resume:
        raise FileExistsError(f'Existing output preserved: {args.output}')
    if args.resume and not (args.output/'protocol.json').is_file():
        raise ValueError('--resume requires an existing protocol.json')
    torch.set_num_threads(args.threads)
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else 'cpu' if args.device == 'auto' else args.device
    checkpoints = discover_checkpoints(args.objective_run, args.condition, args.seeds, args.updates) if args.objective_run else named_paths(args.checkpoint)
    primary = args.primary or (f'{args.condition}_s0_u400' if args.objective_run else next(iter(checkpoints)))
    if primary not in checkpoints:
        raise ValueError('Primary label must name a supplied checkpoint')
    models = {label: load_native_reward(path, device) for label, path in checkpoints.items()}
    states = {k: v[0] for k, v in models.items()}
    has_coherent = any(s.get('format') in ('copt-csil-bc-v1', 'copt-csil-bc-v2') for s in states.values())
    source_files = SOURCE_FILES + (['module/coherent.py', 'agent/coherent.py',
                                  'scripts/csil_experiment.py', 'conf/fixed_csil.yaml'] if has_coherent else [])
    spec = states[primary]['spec']
    if any(s['spec'] != spec for s in states.values()):
        raise ValueError('All checkpoints must share the same environment spec')
    transforms = {k: reward_transform(OmegaConf.create(s['config'])) for k, s in states.items()}
    pref, pref_manifest = {}, {}
    for kind, paths in [('script', args.script_preferences), ('human', args.human_preferences)]:
        if paths:
            data, records, info = prepare_preferences(paths, spec)
            pref[kind] = (data, records)
            pref_manifest[kind] = info
    source_matches = {}
    if args.preference_replay:
        replay = read_replay(args.preference_replay)
        for kind, (data, records) in pref.items():
            original, matched_records, mapping, arrays, info = match_preferences(
                data, records, replay, args.source_action_clip, kind == 'script')
            pref[kind] = (data, matched_records)
            pref_manifest[kind]['source_matching'] = info
            pref_manifest[kind]['bootstrap_unit'] = info['bootstrap_unit']
            pref_manifest[kind]['source_trajectory_ids_recovered'] = True
            pref_manifest[kind]['limitation'] = info['limitation']
            source_matches[kind] = dict(original=original, records=matched_records, mapping=mapping, arrays=arrays)
    episodes, datasets = {}, {}
    if args.d4rl:
        episodes['d4rl'], datasets['d4rl'] = load_d4rl(args.d4rl, args.d4rl_env_id, spec)
    _, minari_manifest = prepare_minari(args, states, spec)
    if minari_manifest:
        datasets['minari'] = minari_manifest
    checkpoint_info = {label: dict(path=str(path), sha256=file_digest(path),
        seed=states[label]['config'].get('seed'), updates=states[label]['pretraining']['updates'],
        training_provenance=states[label]['pretraining']['provenance'],
        architecture=states[label].get('actor_architecture'), observation=states[label].get('actor_observation', {'mode': 'raw'}),
        distribution=states[label].get('actor_distribution'), raw_density_scale=states[label]['reward_scale'],
        training_settings={key: states[label]['config']['agent'].get(key) for key in
            ('actor_lr', 'actor_betas', 'bc_objective', 'bc_loss_scale', 'max_grad_norm')},
        reward_transform=vars(transforms[label]), reward_prior=states[label].get('reward_prior', 'none'),
        density_training=states[label]['config'].get('bc', {}),
        coherent_settings=states[label]['config'].get('csil'),
        training_stage=states[label].get('training_stage', 'bc')) for label, path in checkpoints.items()}
    input_paths = ([args.d4rl] if args.d4rl else []) + args.script_preferences + args.human_preferences
    if args.preference_replay:
        input_paths.append(args.preference_replay)
    if minari_manifest:
        input_paths += [args.expert] + args.exclude_npz
        if args.minari_plan:
            input_paths.append(args.minari_plan)
        input_paths += [Path(v['path']) for v in minari_manifest.values()]
        input_paths += [Path(v['path']).parent/'metadata.json' for v in minari_manifest.values()]
    input_sha256 = {str(Path(p).resolve()): file_digest(p) for p in input_paths}
    protocol = dict(format=FORMAT, primary=primary, checkpoints=checkpoint_info, datasets=datasets,
        input_sha256=input_sha256,
        preferences=pref_manifest, gamma=args.gamma, window_length=args.window_length,
        preference_source_action_clip=args.source_action_clip, gap_bins=args.gap_bins,
        bootstrap=args.bootstrap, seed=args.seed, device=device,
        batch_size=args.batch_size, threads=args.threads, plots=not args.no_plots,
        primary_metrics=['complete-episode/window Spearman', 'script preference accuracy and balanced accuracy'],
        score=('checkpoint reward transform applied to its declared frozen density/ratio reward' if has_coherent
               else 'checkpoint reward transform applied to frozen native log density / action_dim'),
        selection='Predeclared candidates; no automatic model selection or reward calibration',
        training_steps=0, reserved_episodes_loaded=False,
        source_sha256={p: file_digest(ROOT/p) for p in source_files},
        runtime=dict(torch=str(torch.__version__), numpy=np.__version__), command=sys.argv)
    signature_content = {k: v for k, v in protocol.items() if k != 'command'}
    protocol['signature'] = hashlib.sha256(json.dumps(signature_content, sort_keys=True).encode()).hexdigest()
    if args.resume:
        previous = json.loads((args.output/'protocol.json').read_text(encoding='utf-8'))
        if previous.get('signature') != protocol['signature']:
            raise ValueError('Resume protocol/source/data/model/runtime mismatch')
    if args.check_only:
        print(json.dumps(dict(status='checked', **protocol), ensure_ascii=False, allow_nan=False), flush=True)
        return protocol
    args.output.mkdir(parents=True, exist_ok=args.resume)
    if not args.resume:
        write_json(args.output/'protocol.json', protocol)
    if source_matches and not args.resume:
        for kind, match in source_matches.items():
            directory = args.output/'preference_sources'/kind
            directory.mkdir(parents=True)
            write_csv(directory/'matches.csv', match['mapping'])
            np.savez_compressed(directory/'matched_source_arrays.npz', **match['arrays'])
        write_json(args.output/'source_match_receipt.json',
            {str(p.relative_to(args.output)): file_digest(p) for p in (args.output/'preference_sources').rglob('*') if p.is_file()})
    elif source_matches:
        receipt = json.loads((args.output/'source_match_receipt.json').read_text(encoding='utf-8'))
        for relative, sha in receipt.items():
            path = (args.output/relative).resolve()
            if not path.is_relative_to(args.output.resolve()) or file_digest(path) != sha:
                raise ValueError('Source matching artifact differs from its receipt')
    for group, info in minari_manifest.items():
        episodes.setdefault('minari', []).extend(read_episodes(info['path'], info['split']['evaluation'], group, spec))
    results, table = {}, []
    for label, (state, reward) in models.items():
        completion = args.output/'completed'/f'{label}.json'
        if args.resume and completion.exists():
            receipt = json.loads(completion.read_text(encoding='utf-8'))
            for relative, sha in receipt['sha256'].items():
                path = (args.output/relative).resolve()
                if not path.is_relative_to(args.output.resolve()) or file_digest(path) != sha:
                    raise ValueError('Completed evaluation artifact differs from its receipt')
            result_path = (args.output/receipt['result']).resolve()
            if not result_path.is_relative_to(args.output.resolve()):
                raise ValueError('Completed result path escaped output directory')
            results[label] = json.loads(result_path.read_text(encoding='utf-8'))
            table.extend(results[label]['comparison_rows'])
            print(f'Reusing verified completed model {label}', flush=True)
            continue
        print(f'Evaluating {label}', flush=True)
        digest = module_digest(reward)
        target = args.output/label
        attempt = 2
        while target.exists():
            target = args.output/f'{label}_attempt_{attempt:03d}'
            attempt += 1
        target.mkdir()
        summaries, model_table = {}, []
        for name in sorted(episodes, key=lambda x: (x != 'minari', x)):
            data = episodes[name]
            directory = target/name
            directory.mkdir()
            er, wr, arrays = score_trajectories(data, reward, spec, args.batch_size, args.window_length, args.gamma, transforms[label])
            summary = summarize_trajectories(er, wr, args.bootstrap, args.seed)
            write_csv(directory/'episodes.csv', er)
            write_csv(directory/'windows.csv', wr)
            np.savez_compressed(directory/'scores.npz', **arrays)
            write_json(directory/'summary.json', summary)
            if not args.no_plots:
                plot_trajectories(directory, label, er, wr, summary)
            summaries[name] = summary
            model_table.append(dict(model=label, dataset=name, metric='complete_return_spearman', value=summary['full_return']['spearman']))
            model_table.append(dict(model=label, dataset=name, metric='window_spearman', value=summary['windows']['spearman']))
            print(f"  {name}: complete rho={summary['full_return']['spearman']}, window rho={summary['windows']['spearman']}", flush=True)
        for kind, (data, records) in pref.items():
            variants = {'supplied': data}
            if kind in source_matches:
                variants['original'] = source_matches[kind]['original']
            variant_rows = {}
            for variant, variant_data in variants.items():
                name = f'preference_{kind}'+('_original' if variant == 'original' else '')
                directory = target/name
                directory.mkdir()
                rows, summary, arrays = score_preferences(variant_data, records, reward, spec, args.batch_size,
                    args.gamma, transforms[label], args.bootstrap, args.seed)
                summary['data_audit'], summary['action_variant'] = pref_manifest[kind], variant
                if kind in source_matches:
                    wrong = gap_diagnostics(rows, summary, source_matches[kind]['mapping'], args.gap_bins, preference_metrics)
                    summary['return_gap_correlation'] = correlation(
                        [r['true_return_gap'] for r in rows], [r['margin_2_minus_1'] for r in rows])
                    write_csv(directory/'wrong_large_margin.csv', wrong)
                    for index, stratum in enumerate(summary['gap_strata']):
                        model_table.append(dict(model=label, dataset=name, metric=f'gap_bin_{index}_balanced_accuracy',
                            value=stratum['balanced_accuracy']))
                write_csv(directory/'pairs.csv', rows)
                np.savez_compressed(directory/'scores.npz', **arrays)
                write_json(directory/'summary.json', summary)
                summaries[name] = summary
                variant_rows[variant] = rows
                for key in ('accuracy', 'balanced_accuracy', 'majority_baseline'):
                    model_table.append(dict(model=label, dataset=name, metric=key, value=summary[key]))
                print(f"  {kind}/{variant}: accuracy={summary['accuracy']}, balanced={summary['balanced_accuracy']}, majority={summary['majority_baseline']}", flush=True)
            if 'original' in variant_rows:
                compared, comparison = compare_action_variants(variant_rows['supplied'], variant_rows['original'],
                    preference_metrics, args.bootstrap, args.seed)
                write_csv(target/f'{kind}_action_comparison.csv', compared)
                summaries[f'{kind}_action_comparison'] = comparison
                if not args.no_plots:
                    plot_preference_diagnostics(target, label, kind, variant_rows['supplied'], variant_rows['original'], summaries)
                model_table.append(dict(model=label, dataset=kind, metric='original_minus_supplied_accuracy', value=comparison['accuracy_change']))
        assert_frozen(reward, digest, state['reward_scale'])
        if file_digest(checkpoints[label]) != checkpoint_info[label]['sha256']:
            raise RuntimeError('Checkpoint file changed during evaluation')
        results[label] = dict(metrics=summaries, frozen_verified=True, comparison_rows=model_table)
        write_json(target/'summary.json', results[label])
        completion.parent.mkdir(exist_ok=True)
        write_json(completion, dict(result=str((target/'summary.json').relative_to(args.output)),
            sha256={str(p.relative_to(args.output)): file_digest(p) for p in target.rglob('*') if p.is_file()}))
        table.extend(model_table)
    write_csv(args.output/'comparison.csv', table)
    for path, digest in input_sha256.items():
        if file_digest(path) != digest:
            raise RuntimeError(f'Evaluation input changed during scoring: {path}')
    for info in checkpoint_info.values():
        if file_digest(info['path']) != info['sha256']:
            raise RuntimeError('Checkpoint file changed during evaluation')
    pairs = paired_changes(table, checkpoint_info)
    write_csv(args.output/'paired_changes.csv', pairs)
    write_json(args.output/'summary.json', dict(status='completed', primary=primary, models=results,
        training_steps=0, reserved_episodes_loaded=False, automatic_selection=False, paired_budget_changes=pairs))
    lines = ['BC frozen reward evaluation', '', f'Primary model: {primary}. Training updates: 0.', '',
             '| Model | Dataset | Metric | Value |', '| --- | --- | --- | ---: |']
    lines.extend(f"| {r['model']} | {r['dataset']} | {r['metric']} | {r['value']} |" for r in table)
    lines += ['', 'Source-matched preferences group CIs by connected source trajectories; a giant component can limit inference.',
              'Unmatched-mode preferences group exact shared segments only. No automatic quality threshold or model selection.']
    (args.output/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return results


if __name__ == '__main__':
    run(parser().parse_args())
