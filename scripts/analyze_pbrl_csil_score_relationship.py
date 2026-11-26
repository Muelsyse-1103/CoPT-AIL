"""Compare frozen CSIL rewards with D4RL returns on the recorded PbRL segments."""

import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import torch

from csil_reference.experiment import load_checkpoint
from reward_benchmark.common import input_record, new_directory, read_json, verify_inputs, write_json
from scripts.bc_reward_source_diagnostics import match_preferences, read_replay
from scripts.diagnose_csil_pbrl_preference_channels import auc_rank, spearman_matrix
from scripts.evaluate_bc_reward_correlation import load_preference_dataset, validate_preference_spec
from scripts.screen_csil_reward_snapshots import score_steps, write_rows


ROOT = Path(__file__).resolve().parents[1]
CORPORA = {'medium-replay': 500, 'medium-expert': 100}
MODELS = ('bc2750', 'bc4000')
BOOTSTRAP = 4000


def rank_stats(x, y, episode_ids):
    point = spearman_matrix(x, y)
    blocks = [np.flatnonzero(episode_ids == value) for value in np.unique(episode_ids)]
    draws = np.random.default_rng(20261116).integers(len(blocks), size=(BOOTSTRAP, len(blocks)))
    samples = []
    for row in draws:
        idx = np.concatenate([blocks[i] for i in row])
        samples.append(spearman_matrix(x[:, idx], y[:, idx]))
    intervals = np.nanquantile(samples, [.025, .975], axis=0).transpose(1, 2, 0)
    assert np.isfinite(point).all() and np.isfinite(intervals).all()
    return point, intervals


def bucket_stats(corpus, scores, values):
    edges = np.quantile(scores, [.2, .4, .6, .8])
    if len(np.unique(edges)) != len(edges):
        raise ValueError('True-return quintile boundaries are not distinct')
    buckets = np.searchsorted(edges, scores, side='right')
    for model, reward in zip(MODELS, values, strict=True):
        for b in range(5):
            keep = buckets == b
            selected = reward[keep]
            p25, median, p75 = np.quantile(selected, [.25, .5, .75])
            yield dict(corpus=corpus, model=model, bucket=b + 1, segments=int(keep.sum()),
                true_min=float(scores[keep].min()), true_median=float(np.median(scores[keep])),
                true_max=float(scores[keep].max()), reward_mean=float(selected.mean()), reward_median=float(median),
                reward_p25=float(p25), reward_p75=float(p75), reward_negative_fraction=float((selected < 0).mean()))


def evaluate_corpus(name, size, source, rewards, spec, screen):
    # The earlier release audit records the verified files and duplicate eval tail.
    files = [dict(path=path, sha256=sha) for path, sha in zip(source['paths'], source['sha256'], strict=True)]
    files.append(dict(path=source['source'], sha256=source['source_sha256']))
    verify_inputs(files)
    data, tail = [load_preference_dataset(row['path']) for row in files[:2]]
    validate_preference_spec(data, spec)
    assert len(data['label']) == size and data['obs_1'].shape[1] == 100
    assert all(np.array_equal(data[key][-len(tail['label']):], tail[key]) for key in tail)
    replay = read_replay(source['source'])
    _, pair_sources, mapping, raw, matched = match_preferences(data, [{'component': i} for i in range(size)], replay)
    starts_each = np.array([[row[f'start_{side}'] for row in mapping] for side in (1, 2)])
    starts, canonical, inverse = np.unique(starts_each.ravel(), return_index=True, return_inverse=True)
    inverse = inverse.reshape(2, size)
    stops = starts + 99
    episodes = replay['episode_ids'][starts]
    assert np.array_equal(replay['episode_ids'][stops], episodes)
    obs = np.concatenate([data[f'obs_{side}'] for side in (1, 2)])[canonical]
    act = np.concatenate([data[f'action_{side}'] for side in (1, 2)])[canonical]
    source_act = np.concatenate([raw[f'original_actions_{side}'] for side in (1, 2)])[canonical]
    np.testing.assert_array_equal(np.clip(source_act, -.999, .999), act.astype(np.float32))
    truth = np.concatenate([raw[f'true_rewards_{side}'] for side in (1, 2)])[canonical].sum(axis=1)
    np.testing.assert_allclose(truth[inverse[1]] - truth[inverse[0]], [m['true_return_gap'] for m in mapping], atol=1e-10)
    with h5py.File(source['source'], 'r') as archive:
        qpos = archive['infos/qpos'][:, 0]
        displacement = qpos[stops] - qpos[starts]
    model_scores = []
    for name_, model in rewards.items():
        raw_values = score_steps(model, obs.reshape(-1, spec['obs_dim']), act.reshape(-1, len(spec['action_low'])))
        score = raw_values.reshape(len(starts), 100).mean(1)
        model_scores.append(score)
        same = score[inverse[1]] - score[inverse[0]]
        has_preference = data['label'] != .5
        human_auc = auc_rank(data['label'][has_preference] == 1, same[has_preference][None, :])[0]
        np.testing.assert_allclose(human_auc, screen['human_auc'][name_][name], atol=1e-12, rtol=0)
    values = np.stack(model_scores)
    point, ci = rank_stats(np.vstack([truth, displacement]), values, episodes)
    margins = values[:, inverse[1]] - values[:, inverse[0]]
    gap = truth[inverse[1]] - truth[inverse[0]]
    labeled = np.abs(gap) > 1e-10
    groups = np.array([m['component'] for m in pair_sources])
    pair_rho, pair_ci = rank_stats(gap[None, labeled], margins[:, labeled], groups[labeled])
    segments = [dict(corpus=name, source_start=int(start), source_episode=int(episode), steps=100,
                     true_return=float(truth[i]), displacement_m=float(displacement[i]),
                     **{f'{model}_reward_mean': float(values[j, i]) for j, model in enumerate(MODELS)})
                for i, (start, episode) in enumerate(zip(starts, episodes, strict=True))]
    rows = [dict(corpus=name, pair_index=i, left_start=int(starts[left]), right_start=int(starts[right]),
                 human_label=float(data['label'][i]), true_return_difference=float(gap[i]),
                 **{f'{model}_reward_mean_difference': float(margins[j, i]) for j, model in enumerate(MODELS)})
            for i, (left, right) in enumerate(zip(*inverse, strict=True))]
    summary = {}
    for j, m in enumerate(MODELS):
        signed = margins[j, labeled] * np.sign(gap[labeled])
        credit = (signed > 1e-12) + .5 * (np.abs(signed) <= 1e-12)
        summary[m] = dict(spearman_return=float(point[0, j]), return_ci95=ci[0, j].tolist(),
                          spearman_displacement=float(point[1, j]), displacement_ci95=ci[1, j].tolist(),
                          paired_spearman=float(pair_rho[0, j]), paired_ci95=pair_ci[0, j].tolist(),
                          paired_true_direction_agreement=float(credit.mean()), paired_true_direction_correct=float(credit.sum()),
                          human_auc=screen['human_auc'][m][name])
    return segments, rows, list(bucket_stats(name, truth, values)), dict(unique_segments=len(starts),
        source_episodes=len(np.unique(episodes)), pairs=size, pairs_with_true_gap=int(labeled.sum()),
        pair_components=len(np.unique(groups[labeled])), models=summary, matched=matched, input_files=files)


def draw(output, segments, buckets, summary):
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 2, sharex='row', sharey='row', figsize=(11, 7.1), layout='constrained')
    for i, corpus in enumerate(CORPORA):
        selected = [row for row in segments if row['corpus'] == corpus]
        for j, (model, color) in enumerate(zip(MODELS, ('#0072B2', '#D55E00'), strict=True)):
            ax = axes[i, j]
            binned = [row for row in buckets if row['corpus'] == corpus and row['model'] == model]
            ax.scatter([row['true_return'] for row in selected], [row[f'{model}_reward_mean'] for row in selected],
                       s=9, color=color, alpha=.18, linewidths=0, rasterized=True)
            xs = [row['true_median'] for row in binned]
            mid = np.array([row['reward_median'] for row in binned])
            bounds = np.array([[row[k] for row in binned] for k in ('reward_p25', 'reward_p75')])
            ax.errorbar(xs, mid, np.vstack([mid - bounds[0], bounds[1] - mid]), color='#252525',
                        marker='o', linewidth=1.8, markersize=4, capsize=3)
            ax.axhline(0, color='#747474', ls=':', lw=.9)
            rho = summary[corpus]['models'][model]['spearman_return']
            ax.set(title=f'{model.upper()} · {corpus} · ρ={rho:+.2f}', xlabel='True D4RL return over 100 steps')
            if not j:
                ax.set_ylabel('Mean raw learned reward per step')
            ax.grid(alpha=.15)
    fig.suptitle('PbRL Hopper segments · dots: individual segments · black: quintile median and IQR', fontsize=13)
    fig.savefig(output / 'score_relationship.png', dpi=170)
    fig.savefig(output / 'score_relationship.svg')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = new_directory(args.output)
    screen_file = ROOT / 'artifacts/csil_reward_snapshot_screen_20261116/results.json'
    audit_file = ROOT / 'artifacts/csil_pbrl_preference_channels_20261115/results.json'
    screen, audit = read_json(screen_file), read_json(audit_file)
    checkpoints = {m: screen['bc_checkpoints'][m] for m in MODELS}
    verify_inputs(checkpoints.values())
    rewards, spec = {}, None
    for model, checkpoint in checkpoints.items():
        state, _, reward = load_checkpoint(checkpoint['path'])
        assert state['pretraining']['updates'] == int(model[2:]) and state['pretraining']['provenance']['episode_ids'] == [987]
        spec = state['spec'] if spec is None else spec
        assert state['spec'] == spec and reward.scale == 1 / 3 and reward.prior == 'uniform'
        rewards[model] = reward
    all_segments, all_pairs, all_bins, all_stats = [], [], [], {}
    for corpus, size in CORPORA.items():
        statistics = audit['datasets'][corpus.replace('-', '_')]['inputs']
        seg, pairs, bins, estimates = evaluate_corpus(corpus, size, statistics, rewards, spec, screen)
        all_segments.extend(seg)
        all_pairs.extend(pairs)
        all_bins.extend(bins)
        all_stats[corpus] = estimates
        print(corpus, estimates['unique_segments'], estimates['models'], flush=True)
    write_rows(out / 'segments.csv', all_segments)
    write_rows(out / 'pairs.csv', all_pairs)
    write_rows(out / 'return_buckets.csv', all_bins)
    write_json(out / 'results.json', dict(checkpoints=checkpoints, script=input_record(__file__),
        reference_inputs=[input_record(screen_file), input_record(audit_file)], bootstrap=BOOTSTRAP,
        x_axis='sum of the 100 rewards recovered from the original D4RL HDF5',
        y_axis='mean raw frozen reward across the 100 logged actions',
        pair_gap='second segment minus first segment', datasets=all_stats))
    draw(out, all_segments, all_bins, all_stats)


if __name__ == '__main__':
    main()
