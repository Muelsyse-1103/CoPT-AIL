"""Audit frozen CSIL preference scores against human labels and recorded Hopper motion."""

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata

from csil_reference.experiment import load_checkpoint
from dataset.bc_dataset import file_digest
from scripts.bc_reward_source_diagnostics import match_preferences, read_replay
from scripts.evaluate_bc_reward_correlation import action_bounds, load_preference_dataset, validate_preference_spec
from scripts.evaluate_bc_reward_generalization import preference_metrics
from wrappers.fixed_bc_wrapper import reward_transform


ROOT = Path(__file__).resolve().parents[1]
MODELS = ('bc400', 'bc4000')
CHANNELS = ('A_logged', 'B_mean_action', 'C_action_residual')
QUALITY = ('forward_velocity', 'displacement', 'uprightness', 'height_p10', 'low_control_effort')
DATASETS = {'medium_replay': ('hopper-medium-replay-v2', 500),
            'medium_expert': ('hopper-medium-expert-v2', 100)}


def read_inputs(env, count):
    directory = ROOT / 'datasets/preference_transformer' / env
    paths = [directory / f'num{count}_human_{split}.npz' for split in ('train', 'eval')]
    train, tail = [load_preference_dataset(path) for path in paths]
    cut = len(train['label']) - len(tail['label'])
    if len(train['label']) != count or cut <= 0 or not all(
        np.array_equal(train[key][cut:], tail[key]) for key in tail
    ):
        raise ValueError('Unexpected preference split overlap')
    source = ROOT / 'datasets/d4rl' / f'{env}.hdf5'
    receipt = json.loads(source.with_suffix('.receipt.json').read_text(encoding='utf-8'))
    if file_digest(source) != receipt['sha256']:
        raise ValueError(f'Original D4RL dataset differs from download receipt: {source}')
    records = [{'component': i} for i in range(count)]
    _, _, mapping, _, matched = match_preferences(train, records, read_replay(source))
    episodes = np.asarray([[row[f'source_episode_{side}'] for side in (1, 2)] for row in mapping])
    steps = train['obs_1'].shape[1]
    if steps != 100:
        raise ValueError(f'Unexpected preference length: {steps}')
    quality = []
    with h5py.File(source, 'r') as replay:
        for side in (1, 2):
            starts = np.array([row[f'start_{side}'] for row in mapping])
            obs = train[f'obs_{side}']
            qpos = np.stack([replay['infos/qpos'][start:start + steps, :3] for start in starts])
            qvel_x = np.stack([replay['infos/qvel'][start:start + steps, 0] for start in starts])
            np.testing.assert_allclose(obs[:, :, :2], qpos[:, :, 1:3], rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(obs[:, :, 5], np.clip(qvel_x, -10, 10), rtol=1e-6, atol=1e-6)
            quality.append(np.vstack([
                qvel_x.mean(axis=1), qpos[:, -1, 0] - qpos[:, 0, 0],
                -np.abs(qpos[:, :, 2]).mean(axis=1), np.quantile(qpos[:, :, 1], .1, axis=1),
                -np.square(train[f'action_{side}']).sum(axis=2).mean(axis=1),
            ]))
    info = dict(paths=[str(path) for path in paths], sha256=[file_digest(path) for path in paths],
                source=str(source), source_sha256=receipt['sha256'], source_matches=matched, tail_start=cut)
    return train, episodes, quality[1] - quality[0], info


@torch.inference_mode()
def channel_margins(actor, reward, spec, data, transform, gamma):
    validate_preference_spec(data, spec)
    low, high = action_bounds(spec)
    sides, sigma, residual = [], [], []
    for side in (1, 2):
        obs, actions = data[f'obs_{side}'], data[f'action_{side}']
        x = torch.from_numpy(obs.astype(np.float32).reshape(-1, spec['obs_dim']))
        u = torch.from_numpy(np.clip(2 * (actions - low) / (high - low) - 1, -1, 1)
                             .astype(np.float32).reshape(-1, len(low)))
        scores = []
        for states, logged in zip(x.split(4096), u.split(4096), strict=True):
            distribution = actor(states)
            # Same condition s and same frozen reward in A and B. Only a changes.
            mean_action = distribution.mean
            scores.append(torch.cat([reward(states, logged), reward(states, mean_action)], dim=1).numpy())
            sigma.append(distribution.log_std.exp().flatten().numpy())
            residual.append((mean_action - logged).abs().flatten().numpy())
        a, b = transform(np.concatenate(scores).astype(np.float64).T).reshape(2, *obs.shape[:2])
        sides.append(np.stack([a, b, a - b]))
    diff = sides[1] - sides[0]
    modes = {'undiscounted': diff.sum(axis=2), 'discounted': diff @ (gamma ** np.arange(diff.shape[2]))}
    for margins in modes.values():
        np.testing.assert_allclose(margins[0], margins[1] + margins[2], rtol=1e-12, atol=1e-12)
    std = np.concatenate(sigma)
    stats = dict(latent_std_quantiles=np.quantile(std, [.01, .1, .5, .9, .99]).tolist(),
                 latent_std_below_point01_fraction=float(np.mean(std < .01)),
                 latent_std_theoretical_min=float(np.exp(actor.log_std_bounds[0])),
                 mean_absolute_unit_action_residual=float(np.mean(np.concatenate(residual))))
    return modes, stats


def groups_from_source(episodes):
    _, indices = np.unique(episodes, return_inverse=True)
    edges = indices.reshape(-1, 2)
    graph = csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
                       shape=(indices.max() + 1,) * 2)
    _, components = connected_components(graph, directed=False)
    return components[edges[:, 0]]


def cluster_draws(groups, repeats, rng):
    blocks = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    if len(blocks) < 2:
        raise ValueError('At least two source-trajectory groups are needed for a bootstrap interval')
    for draw in rng.integers(len(blocks), size=(repeats, len(blocks))):
        yield np.concatenate([blocks[i] for i in draw])


def auc_rank(y, values):
    positives = y.sum()
    negatives = len(y) - positives
    return ((rankdata(values, axis=1)[:, y].sum(axis=1) - positives * (positives + 1) / 2)
            / (positives * negatives))


def spearman_matrix(a, b):
    def normalized_ranks(x):
        ranks = rankdata(x, axis=1)
        centered = ranks - ranks.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(centered, axis=1, keepdims=True)
        return np.divide(centered, norm, out=np.full_like(centered, np.nan), where=norm > 0)

    return normalized_ranks(a) @ normalized_ranks(b).T


def estimate(labels, episodes, margins, qualities, repeats, seed):
    # Both models and all channels use the same bootstrap draw on each repetition.
    rng = np.random.default_rng(seed)
    eligible = labels != .5
    y = labels[eligible] == 1
    groups = groups_from_source(episodes)
    values = margins[:, eligible]
    auc = auc_rank(y, values)
    # Independent orientation/accuracy check, by positive–negative score comparisons.
    diffs = values[:, y, None] - values[:, None, ~y]
    np.testing.assert_allclose(auc, (diffs > 0).mean(axis=(1, 2)) + .5 * (diffs == 0).mean(axis=(1, 2)))
    sampled_auc = np.array([auc_rank(y[ix], values[:, ix])
                            for ix in cluster_draws(groups[eligible], repeats, rng)
                            if 0 < y[ix].sum() < len(ix)])
    if len(sampled_auc) < .9 * repeats:
        raise ValueError('Too many single-class bootstrap replicates')
    auc_intervals = np.quantile(sampled_auc, [.025, .975], axis=0).T
    rho = spearman_matrix(margins, qualities)
    rho_decisive = spearman_matrix(values, qualities[:, eligible])
    # CI for the original logged-action score, across all pairs including human ties.
    a_rows = [0, 3, 6, 9]
    a_values = margins[a_rows]
    sampled_rho = np.array([spearman_matrix(a_values[:, ix], qualities[:, ix])
                            for ix in cluster_draws(groups, repeats, rng)])
    rho_intervals = np.nanquantile(sampled_rho, [.025, .975], axis=0).transpose(1, 2, 0)
    label_rho = spearman_matrix(labels[None, :], qualities)[0]
    return dict(auc=auc, auc_ci95=auc_intervals, valid_auc_draws=len(sampled_auc), rho=rho,
                rho_decisive=rho_decisive, a_rho_ci95=dict(zip(a_rows, rho_intervals, strict=True)),
                label_rho=label_rho, labeled_pairs=int(eligible.sum()), all_pairs=len(labels),
                groups=int(len(np.unique(groups[eligible]))), all_pair_groups=int(len(np.unique(groups))),
                largest_group=int(np.unique(groups[eligible], return_counts=True)[1].max()))


def evaluate_dataset(key, models, bootstrap, seed):
    data, episodes, qualities, info = read_inputs(*DATASETS[key])
    labels = data['label']
    modalities = ('undiscounted', 'discounted')
    scored, spread = {}, {}
    for name, (state, actor, reward, transform, gamma) in models.items():
        scored[name], spread[name] = channel_margins(actor, reward, state['spec'], data, transform, gamma)
    modes = [(model, mode, channel) for model in MODELS for mode in modalities for channel in CHANNELS]
    flat = np.vstack([scored[model][mode][CHANNELS.index(channel)] for model, mode, channel in modes])
    cut = info['tail_start']
    splits = dict(full=slice(None), excluding_eval_tail=slice(0, cut), upstream_eval_tail=slice(cut, None))
    summary, pair_rows = {}, []
    for split, ix in splits.items():
        stats = estimate(labels[ix], episodes[ix], flat[:, ix], qualities[:, ix], bootstrap, seed)
        keep = labels[ix] != .5
        results = {}
        for i, (model, mode, channel) in enumerate(modes):
            row = dict(model=model, aggregation=mode, channel=channel, auc=float(stats['auc'][i]),
                       auc_ci95=stats['auc_ci95'][i].tolist(),
                       **preference_metrics(labels[ix], flat[i, ix]),
                       quality_spearman_all=dict(zip(QUALITY, stats['rho'][i].tolist(), strict=True)),
                       quality_spearman_decisive=dict(zip(QUALITY, stats['rho_decisive'][i].tolist(), strict=True)))
            if i in stats['a_rho_ci95']:
                row['quality_spearman_all_ci95'] = dict(zip(QUALITY, stats['a_rho_ci95'][i].tolist(), strict=True))
                a, b, c = flat[i:i + 3, ix]
                row['channel_contributions'] = dict(
                    a_b_spearman=float(spearman_matrix(a[None, keep], b[None, keep])[0, 0]),
                    a_c_spearman=float(spearman_matrix(a[None, keep], c[None, keep])[0, 0]),
                    c_abs_margin_gt_b=int(np.count_nonzero(np.abs(c[keep]) > np.abs(b[keep]))),
                    change_b_to_a=int(np.count_nonzero(np.sign(a[keep]) != np.sign(b[keep]))),
                )
            results[f'{model}/{mode}/{channel}'] = row
        summary[split] = dict(
            **{k: stats[k] for k in ('valid_auc_draws', 'labeled_pairs', 'all_pairs', 'groups', 'all_pair_groups', 'largest_group')},
            label_spearman_all=dict(zip(QUALITY, stats['label_rho'].tolist(), strict=True)), results=results)
    for index, label in enumerate(labels):
        pair_rows.append(dict(dataset=key, pair_index=index, in_eval_tail=index >= cut, label=float(label),
            source_episode_1=int(episodes[index, 0]), source_episode_2=int(episodes[index, 1]),
            **{f'delta_{name}': float(qualities[i, index]) for i, name in enumerate(QUALITY)},
            **{f'{m}_{mode}_{c}': float(flat[i, index]) for i, (m, mode, c) in enumerate(modes)}))
    return dict(inputs=info, splits=summary, bc_policy_std=spread), pair_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--previous-eval', type=Path,
                        default=ROOT / 'artifacts/csil_pbrl_human_eval_20261115/results.json')
    parser.add_argument('--bootstrap', type=int, default=4000)
    parser.add_argument('--seed', type=int, default=20261115)
    args = parser.parse_args()
    if args.bootstrap < 100 or args.output.exists():
        parser.error('Use at least 100 bootstrap draws and a new output directory')
    torch.set_num_threads(1)
    earlier = json.loads(args.previous_eval.read_text(encoding='utf-8'))
    models, model_receipts = {}, {}
    for model in MODELS:
        recorded = earlier['checkpoints'][model]
        source = Path(recorded['path'])
        if file_digest(source) != recorded['sha256']:
            raise ValueError(f'Reward checkpoint differs from the prior assessment: {model}')
        state, actor, reward = load_checkpoint(source)
        provenance = state['pretraining']['provenance']
        if provenance['episode_ids'] != [987] or state['pretraining']['updates'] != int(model[2:]):
            raise ValueError(f'Unexpected BC checkpoint provenance: {model}')
        cfg = json.loads(Path(recorded['protocol']).read_text(encoding='utf-8'))['native']['protocol']['config']
        transform = reward_transform(OmegaConf.create(cfg))
        if transform.mode != 'raw' or vars(transform) != recorded['reward_transform']:
            raise ValueError(f'Expected the original frozen raw reward transform: {model}')
        models[model] = (state, actor, reward, transform, float(cfg['gamma']))
        model_receipts[model] = recorded['sha256']
    report = dict(bootstrap=dict(repeats=args.bootstrap, seed=args.seed, unit='components of paired source episodes'),
                  score_direction='clip 2 minus clip 1, label=1 prefers clip 2, AUC excludes label=0.5',
                  reward_hashes=model_receipts, datasets={})
    rows = []
    for key in DATASETS:
        result, pair_rows = evaluate_dataset(key, models, args.bootstrap, args.seed)
        report['datasets'][key] = result
        rows.extend(pair_rows)
        print(f'{key}: {len(pair_rows)} pairs matched and scored', flush=True)
    args.output.mkdir(parents=True)
    (args.output / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with (args.output / 'pair_channels.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
