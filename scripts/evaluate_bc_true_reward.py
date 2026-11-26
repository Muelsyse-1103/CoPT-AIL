"""Evaluate unchanged pure-BC rewards on cached, episode-disjoint Hopper-v5 data.

No training, sign selection, calibration, network download, or policy rollout.
Reserve IDs before scoring; the reserved episodes are never loaded by this CLI.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
import torch

from dataset.bc_dataset import file_digest
from scripts.evaluate_bc_reward_correlation import correlation, load_native_reward, segment_arrays
from wrappers.fixed_bc_wrapper import assert_frozen, module_digest


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def choose_splits(available, excluded, evaluation_count, reserved_count, seed):
    eligible = sorted(set(map(int, available)) - set(map(int, excluded)))
    if evaluation_count < 2 or reserved_count < 2 or len(eligible) < evaluation_count + reserved_count:
        raise ValueError('Insufficient independent episodes for evaluation and reserve')
    order = np.random.default_rng(seed).permutation(eligible)
    return dict(evaluation=order[:evaluation_count].tolist(),
                reserved=order[evaluation_count:evaluation_count + reserved_count].tolist(),
                excluded=sorted(set(map(int, excluded))))


def verify_metadata(metadata, spec):
    source_spec = json.loads(metadata['env_spec'])
    if (source_spec['id'] != spec['env_id'] or source_spec['kwargs'] != spec['env_kwargs']
            or source_spec['max_episode_steps'] != spec['max_episode_steps']):
        raise ValueError('Dataset environment/version/kwargs/horizon mismatch')
    obs = json.loads(metadata['observation_space'])
    actions = json.loads(metadata['action_space'])
    if (obs['shape'] != [spec['obs_dim']] or actions['low'] != spec['action_low']
            or actions['high'] != spec['action_high']):
        raise ValueError('Dataset observation or action space mismatch')


def read_episodes(path, ids, group, spec):
    episodes = []
    with h5py.File(path, 'r') as archive:
        for episode_id in ids:
            item = archive[f'episode_{episode_id}']
            obs, act, rew = (item[k][()] for k in ('observations', 'actions', 'rewards'))
            term, trunc = item['terminations'][()], item['truncations'][()]
            n = len(act)
            if obs.shape != (n + 1, spec['obs_dim']) or rew.shape != (n,):
                raise ValueError('Expected T+1 observations and T actions/rewards')
            if (term.shape != (n,) or trunc.shape != (n,) or n == 0
                    or not np.isin(term, [0, 1]).all() or not np.isin(trunc, [0, 1]).all()):
                raise ValueError('Invalid episode boundaries')
            ends = term.astype(bool) | trunc.astype(bool)
            if not ends[-1] or ends[:-1].any():
                raise ValueError('Require complete episodes without internal termination')
            segment = dict(observations=obs[:-1], actions=act, rewards=rew,
                           group=group, episode_id=int(episode_id),
                           episode_key=f'{group}:{episode_id}')
            segment_arrays(segment, episode_id, spec)
            episodes.append(segment)
    return episodes


def score_episodes(episodes, reward, spec, batch_size, window_length):
    if min(batch_size, window_length) < 1:
        raise ValueError('Batch and window lengths must be positive')
    device = next(reward.parameters()).device
    low, high = np.asarray(spec['action_low']), np.asarray(spec['action_high'])
    episode_rows, window_rows, raw = [], [], {}
    with torch.inference_mode():
        for episode in episodes:
            obs, actions, true = segment_arrays(episode, episode['episode_key'], spec)
            unit = np.clip(2 * (actions - low) / (high - low) - 1, -1, 1).astype(np.float32)
            parts = []
            for start in range(0, len(obs), batch_size):
                states = torch.as_tensor(obs[start:start + batch_size], device=device)
                acts = torch.as_tensor(unit[start:start + batch_size], device=device)
                parts.append(reward(states, acts).flatten().cpu().numpy())
            scores = np.concatenate(parts).astype(np.float64)
            if len(scores) != len(true) or not np.isfinite(scores).all():
                raise FloatingPointError('Invalid BC scores')
            identity = {k: episode[k] for k in ('group', 'episode_id', 'episode_key')}
            episode_rows.append(dict(identity, length=len(true), true_return=float(true.sum()),
                                     predicted_return=float(scores.sum()),
                                     true_mean=float(true.mean()), predicted_mean=float(scores.mean()),
                                     predicted_std=float(scores.std())))
            for start in range(0, len(true) - window_length + 1, window_length):
                end = start + window_length
                window_rows.append(dict(identity, start=start, length=window_length,
                                        true_return=float(true[start:end].sum()),
                                        predicted_return=float(scores[start:end].sum())))
            # Ground truth is recorded separately; it never enters reward.forward.
            raw[episode['episode_key'] + ':score'] = scores
            raw[episode['episode_key'] + ':true'] = true
    return episode_rows, window_rows, raw


def pair_accuracy(rows):
    """All unequal-return, cross-episode pairs; prediction ties get half credit."""
    if len(rows) < 2:
        return None
    true = np.asarray([r['true_return'] for r in rows])
    scores = np.asarray([r['predicted_return'] for r in rows])
    ids = np.asarray([r['episode_key'] for r in rows])
    i, j = np.triu_indices(len(rows), 1)
    eligible = (ids[i] != ids[j]) & (true[i] != true[j])
    if not eligible.any():
        return None
    expected = np.sign(true[i[eligible]] - true[j[eligible]])
    actual = np.sign(scores[i[eligible]] - scores[j[eligible]])
    return float(np.mean((expected == actual).astype(float) + .5 * (actual == 0)))


def metric(rows, bootstrap, seed, x='true_return', y='predicted_return'):
    values = correlation([r[x] for r in rows], [r[y] for r in rows])
    values.update(rows=len(rows), episodes=len({r['episode_key'] for r in rows}), ci95=None)
    if values['pearson'] is None or values['episodes'] < 2 or bootstrap == 0:
        return values
    # Stratify source groups, and resample entire episodes, retaining their windows.
    strata = {}
    for i, row in enumerate(rows):
        strata.setdefault(row['group'], {}).setdefault(row['episode_key'], []).append(i)
    if any(len(group) < 2 for group in strata.values()):
        return values
    a, b = np.asarray([r[x] for r in rows]), np.asarray([r[y] for r in rows])
    rng = np.random.default_rng(seed)
    samples = {key: [] for key in ('pearson', 'spearman')}
    for _ in range(bootstrap):
        indices = []
        for group in strata.values():
            blocks = list(group.values())
            indices.extend(i for j in rng.integers(len(blocks), size=len(blocks)) for i in blocks[j])
        estimate = correlation(a[indices], b[indices])
        for key in samples:
            if estimate[key] is not None:
                samples[key].append(estimate[key])
    # Avoid reporting a CI based on only a handful of nondegenerate replicates.
    values['ci95'] = {key: np.quantile(v, [.025, .975]).tolist()
                      if len(v) >= max(20, .8 * bootstrap) else None for key, v in samples.items()}
    values['bootstrap_valid'] = {k: len(v) for k, v in samples.items()}
    values['bootstrap_unit'] = 'whole episode, stratified by source group'
    return values


def summarize(episodes, windows, raw, bootstrap, seed):
    prefix = [r for r in windows if r['start'] == 0]
    result = dict(episodes=len(episodes), transitions=sum(r['length'] for r in episodes),
                  prefix=metric(prefix, bootstrap, seed),
                  windows=metric(windows, bootstrap, seed),
                  full_return=metric(episodes, bootstrap, seed),
                  episode_mean=metric(episodes, bootstrap, seed, 'true_mean', 'predicted_mean'),
                  prefix_pair_accuracy=pair_accuracy(prefix),
                  length_vs_true_return=correlation([r['length'] for r in episodes],
                                                    [r['true_return'] for r in episodes]),
                  length_vs_predicted_return=correlation([r['length'] for r in episodes],
                                                         [r['predicted_return'] for r in episodes]),
                  groups={})
    result['per_transition'] = correlation(
        np.concatenate([v for k, v in raw.items() if k.endswith(':true')]),
        np.concatenate([v for k, v in raw.items() if k.endswith(':score')]))
    for group in sorted({r['group'] for r in episodes}):
        er = [r for r in episodes if r['group'] == group]
        pr = [r for r in prefix if r['group'] == group]
        wr = [r for r in windows if r['group'] == group]
        result['groups'][group] = dict(episodes=len(er), mean_length=float(np.mean([r['length'] for r in er])),
            true_return_range=[min(r['true_return'] for r in er), max(r['true_return'] for r in er)],
            prefix=metric(pr, 0, seed), windows=metric(wr, 0, seed), full_return=metric(er, 0, seed))
    return result


def provisional_screen(summary):
    """A predeclared engineering screen, not a theorem or permission to train."""
    primary = summary['prefix']
    checks = dict(at_least_20_prefix_episodes=primary['episodes'] >= 20,
                  prefix_pearson_at_least_080=primary['pearson'] is not None and primary['pearson'] >= .8,
                  prefix_spearman_at_least_080=primary['spearman'] is not None and primary['spearman'] >= .8,
                  full_return_pearson_positive=summary['full_return']['pearson'] is not None and summary['full_return']['pearson'] > 0,
                  both_group_prefix_spearman_positive=all(
                      v['prefix']['spearman'] is not None and v['prefix']['spearman'] > 0
                      for v in summary['groups'].values()))
    ci = primary.get('ci95')
    checks['prefix_spearman_ci_lower_at_least_060'] = bool(
        ci and ci['spearman'] is not None and ci['spearman'][0] >= .6)
    return dict(passed=all(checks.values()), checks=checks, test_confirmation_required=True,
                downstream_training_authorized=False)


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_primary(output, label, episodes, windows, summary, window_length):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    prefix = [r for r in windows if r['start'] == 0]
    for ax, rows, key, title in zip(axes, (prefix, episodes), ('prefix', 'full_return'),
                                   (f'First {window_length} steps', 'Complete episodes')):
        for group, color in (('expert', '#0072B2'), ('medium', '#D55E00')):
            selected = [r for r in rows if r['group'] == group]
            ax.scatter([r['true_return'] for r in selected], [r['predicted_return'] for r in selected],
                       s=26, alpha=.75, color=color, label=f'{group} (n={len(selected)})')
        stats = summary[key]
        r = 'undefined' if stats['pearson'] is None else f"{stats['pearson']:.3f}"
        rho = 'undefined' if stats['spearman'] is None else f"{stats['spearman']:.3f}"
        ax.set(title=f'{title}\nPearson={r}; Spearman={rho}', xlabel='Recorded environment return',
               ylabel='Pure BC reward sum (log density / 3)')
        ax.legend(fontsize=9)
        ax.grid(alpha=.18)
    fig.suptitle(f'Hopper-v5 {label} | unchanged checkpoint | evaluation only')
    fig.savefig(output / 'correlation.png', dpi=180)
    fig.savefig(output / 'correlation.svg')
    plt.close(fig)


def run(args):
    if min(args.batch_size, args.window_length, args.threads) < 1 or args.bootstrap < 100:
        raise ValueError('Invalid evaluation settings')
    if args.output.exists():
        raise FileExistsError(f'Existing output is preserved: {args.output}')
    torch.set_num_threads(args.threads)
    checkpoints = {}
    for item in args.checkpoint:
        label, path = item.split('=', 1)
        if not re.fullmatch(r'[A-Za-z0-9_-]+', label) or label in checkpoints:
            raise ValueError('Checkpoint labels must be unique simple names')
        checkpoints[label] = Path(path).resolve()
    if args.primary not in checkpoints:
        raise ValueError('Primary label must name a supplied checkpoint')
    states = {label: torch.load(path, map_location='cpu', weights_only=True) for label, path in checkpoints.items()}
    spec = states[args.primary]['spec']
    if spec['env_id'] != 'Hopper-v5':
        raise ValueError('This protocol is for Hopper-v5')
    expert_ids = set()
    for state in states.values():
        if state['spec'] != spec or state['reward_scale'] != 1 / 3:
            raise ValueError('All checkpoints must share the Hopper spec and log-density/3 reward')
        provenance = state['pretraining']['provenance']
        if provenance['sha256'] != file_digest(args.expert):
            raise ValueError('Supply the exact BC training dataset for exclusion')
        expert_ids.update(provenance['episode_ids'])
    with np.load(args.expert, allow_pickle=False) as archive:
        meta = json.loads(str(archive['metadata_json'].item()))
        if meta['source_dataset'] != 'mujoco/hopper/expert-v0':
            raise ValueError('Training data source does not match cached expert corpus')
    excluded = dict(expert=expert_ids, medium=set())
    exclusion_files = {}
    for directory in args.exclude_diagnostics:
        for group, filename in (('expert', 'expert_holdout.npz'), ('medium', 'medium.npz')):
            path = directory / filename
            with np.load(path, allow_pickle=False) as archive:
                excluded[group].update(map(int, np.unique(archive['episode_id'])))
            exclusion_files[str(path.resolve())] = file_digest(path)
    source, splits = {}, {}
    for index, group in enumerate(('expert', 'medium')):
        directory = args.cache / f'{group}-v0/data'
        metadata_path, data_path = directory / 'metadata.json', directory / 'main_data.hdf5'
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        verify_metadata(metadata, spec)
        if metadata['dataset_id'] != f'mujoco/hopper/{group}-v0':
            raise ValueError('Wrong cached data source')
        with h5py.File(data_path, 'r') as archive:
            available = [int(k.split('_', 1)[1]) for k in archive if k.startswith('episode_')]
        splits[group] = choose_splits(available, excluded[group], args.episodes_per_group,
                                     args.reserved_per_group, args.seed + index)
        source[group] = dict(path=str(data_path.resolve()), sha256=file_digest(data_path),
                             metadata_sha256=file_digest(metadata_path), dataset_id=metadata['dataset_id'])
    # Persist the protocol BEFORE reading evaluation rewards or scoring a checkpoint.
    args.output.mkdir(parents=True)
    protocol = dict(format='pure-bc-true-reward-v1', source=source, splits=splits, spec=spec,
                    primary_label=args.primary, seed=args.seed, window_length=args.window_length,
                    bootstrap=args.bootstrap, exclusion_files=exclusion_files,
                    checkpoints={k: dict(path=str(v), sha256=file_digest(v)) for k, v in checkpoints.items()},
                    training_steps=0, reward_fitting=False, score_transform='none; log pi(a|s)/3',
                    selection_rule='seeded complete episodes; no return filtering',
                    primary_metric='first fixed-length prefix per episode; Pearson and Spearman',
                    reserved_split_status='IDs recorded; episodes not loaded or scored',
                    provisional_screen='prefix Pearson>=.8, Spearman>=.8, Spearman CI lower>=.6, '
                        'at least 20 prefix episodes, positive full-return Pearson and both group prefix Spearman',
                    screen_status='engineering proposal, not user-approved acceptance criteria',
                    runtime=dict(torch=str(torch.__version__), numpy=np.__version__),
                    evaluator_sha256=file_digest(Path(__file__)), command=sys.argv)
    write_json(args.output / 'protocol.json', protocol)
    episodes = []
    for group in ('expert', 'medium'):
        episodes.extend(read_episodes(source[group]['path'], splits[group]['evaluation'], group, spec))
    summaries, table = {}, []
    for label, path in checkpoints.items():
        _, reward = load_native_reward(path, 'cpu')
        before = module_digest(reward)
        er, wr, raw = score_episodes(episodes, reward, spec, args.batch_size, args.window_length)
        assert_frozen(reward, before, 1 / 3)
        summary = summarize(er, wr, raw, args.bootstrap, args.seed)
        summary['screen'] = provisional_screen(summary)
        summaries[label] = summary
        target = args.output / label
        target.mkdir()
        write_json(target / 'summary.json', summary)
        write_csv(target / 'episodes.csv', er)
        write_csv(target / 'windows.csv', wr)
        np.savez_compressed(target / 'scores.npz', **raw)
        if label == args.primary:
            plot_primary(target, label, er, wr, summary, args.window_length)
        row = dict(label=label, prefix_pearson=summary['prefix']['pearson'],
                   prefix_spearman=summary['prefix']['spearman'],
                   window_pearson=summary['windows']['pearson'],
                   window_spearman=summary['windows']['spearman'],
                   full_return_pearson=summary['full_return']['pearson'],
                   full_return_spearman=summary['full_return']['spearman'],
                   prefix_pair_accuracy=summary['prefix_pair_accuracy'], screen_passed=summary['screen']['passed'])
        table.append(row)
        print(json.dumps(row), flush=True)
    write_csv(args.output / 'comparison.csv', table)
    write_json(args.output / 'summary.json', dict(primary=args.primary, models=summaries,
        reserved_split_scored=False, training_steps=0,
        note='Exploratory evaluation only. No automatic model selection or policy training.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, action='append', help='label=bc.pt')
    parser.add_argument('--primary', default='e128')
    parser.add_argument('--expert', type=Path, default=ROOT / 'experts/Hopper-v5.npz')
    parser.add_argument('--cache', type=Path, default=ROOT / 'experts/minari_cache/mujoco/hopper')
    parser.add_argument('--exclude-diagnostics', action='append', type=Path,
                        default=[ROOT / 'experts/diagnostics/hopper_seed20260926'])
    parser.add_argument('--episodes-per-group', type=int, default=40)
    parser.add_argument('--reserved-per-group', type=int, default=40)
    parser.add_argument('--seed', type=int, default=20261001)
    parser.add_argument('--window-length', type=int, default=100)
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
