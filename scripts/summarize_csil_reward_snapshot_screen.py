"""Check shortlist sensitivity on the alternate continuation and paired reset seeds."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch

from csil_reference.experiment import load_checkpoint
from reward_benchmark.common import read_json, verify_inputs, write_json
from scripts.screen_csil_reward_snapshots import (
    LowerTailReward, ROOT, TAIL_LABEL, TAIL_SLOPE, TAIL_THRESHOLD, read_rows, row_key, score_steps,
)


def compare(results, branch):
    pairs = [p for p in read_rows(branch / 'pairs.csv') if p['status'] == 'both_survive' and all(
        not p[k].startswith('max_') for k in ('left', 'right'))]
    by_candidate = defaultdict(dict)
    for row in read_rows(results / 'branch_scores.csv'):
        by_candidate[row['candidate_reward']][row_key(row)] = (float(row['short']), float(row['full_shared_kl']))
    groups = {'primary_0.25m': [p for p in pairs if abs(float(p['delta_displacement'])) >= .25],
              'alternate_0.10m': [p for p in pairs if p['continuation'] == 'high400'
                                  and abs(float(p['delta_displacement'])) >= .10]}
    outputs = {}
    for name, subset in groups.items():
        distance = np.array([float(row['delta_displacement']) for row in subset])
        seed = np.array([int(row['reset_seed']) for row in subset])
        unique = np.unique(seed)
        masks = [seed == k for k in unique]
        sampled = np.random.default_rng(8620).integers(len(masks), size=(4000, len(masks)))
        summaries, summaries_raw = {}, {}
        for model, scores in by_candidate.items():
            left = np.array([scores[row_key(p, p['left'])] for p in subset])
            right = np.array([scores[row_key(p, p['right'])] for p in subset])
            margin = (right - left) * np.sign(distance[:, None])
            correct = (margin > 1e-8) + .5 * (np.abs(margin) <= 1e-8)
            regret = (1 - correct) * np.abs(distance[:, None])
            means = np.array([np.stack([correct[use].mean(0), regret[use].mean(0)]) for use in masks])
            summaries_raw[model] = means
        for model, values in summaries_raw.items():
            paired = values - summaries_raw['bc4000']
            ci = np.quantile(paired[sampled].mean(1), [.025, .975], axis=0)
            means = values.mean(0)
            summaries[model] = {metric: dict(agreement=float(means[0, i]), regret_m=float(means[1, i]),
                difference_vs_4000_agreement_ci95=ci[:, 0, i].tolist(), difference_vs_4000_regret_ci95=ci[:, 1, i].tolist())
                for i, metric in enumerate(('short', 'full'))}
        outputs[name] = dict(pairs=len(subset), reset_seeds=len(unique), models=summaries)
    return outputs


def verify_transform(summary):
    _, _, reward = load_checkpoint(summary['bc_checkpoints']['bc4000']['path'])
    transformed = LowerTailReward(reward.actor)
    with np.load(ROOT / 'artifacts/csil_reward_50k_audit_20261114/rollouts.npz', allow_pickle=False) as archive:
        obs, actions = archive['obs'], archive['actions']
    raw, updated = [score_steps(model, obs, actions) for model in (reward, transformed)]
    tail = raw < TAIL_THRESHOLD
    np.testing.assert_array_equal(updated[~tail], raw[~tail])
    np.testing.assert_allclose(updated[tail], TAIL_THRESHOLD + TAIL_SLOPE * (raw[tail] - TAIL_THRESHOLD), atol=2e-6, rtol=0)
    assert np.all(updated[tail] > raw[tail])
    return dict(steps=len(raw), unchanged=int((~tail).sum()), raised=int(tail.sum()))


def plot(root, rows):
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})
    real = [row for row in rows if row['model'] != TAIL_LABEL]
    smooth, = [row for row in rows if row['model'] == TAIL_LABEL]
    steps = np.array([int(row['model'][2:]) for row in real])
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.9), layout='constrained')
    panels = (('Both branches survive', 'Agreement', (('short_agreement', '5/10-step window'), ('full_agreement', '100-step proxy'))),
              ('High-forward logged rollouts', 'Raw reward at 1st percentile', (('high_reward_p01', 'Original reward'),)),
              ('Both branches survive', 'Mean displacement regret (m)', (('short_regret_m', '5/10-step window'), ('full_regret_m', '100-step proxy'))),
              ('Human preferences', 'ROC AUC', (('auc_medium-replay', 'Medium-replay'), ('auc_medium-expert', 'Medium-expert'))))
    for ax, (title, ylabel, lines) in zip(axes.flat, panels, strict=True):
        for color, (metric, label) in zip(('#0072B2', '#D55E00'), lines):
            ax.plot(steps, [float(row[metric]) for row in real], color=color, marker='o', ms=4, label=label)
            if metric != 'short_agreement' and metric != 'short_regret_m':
                ax.scatter(4000, float(smooth[metric]), marker='D', s=36, facecolor='none', edgecolor=color, zorder=3)
        ax.set_title(title, loc='left')
        ax.set_ylabel(ylabel)
        ax.set_xticks((400, 800, 1200, 1600, 2500, 3000, 3500, 4000))
        ax.grid(axis='y', alpha=.2)
        if len(lines) > 1:
            ax.legend(fontsize=8, frameon=False)
        if ylabel == 'Agreement':
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if ylabel == 'ROC AUC':
            ax.axhline(.5, color='#777777', linewidth=.7)
    for ax in axes[-1]:
        ax.set_xlabel('BC gradient updates')
    fig.suptitle('Episode 987 · Fixed branch pool · Diamond: BC4000 tail variant', fontsize=13)
    fig.savefig(root / 'snapshot_screen.png', dpi=170)
    fig.savefig(root / 'snapshot_screen.svg')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('--branch', type=Path, default=ROOT / 'artifacts/csil_same_state_windows_20261115')
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = read_json(args.result / 'results.json')
    verify_inputs([*results['bc_checkpoints'].values(), *results['source'].values()])
    preferences = read_json(ROOT / 'artifacts/csil_pbrl_preference_channels_20261115/results.json')['datasets']
    for item in preferences.values():
        source = item['inputs']
        verify_inputs(dict(path=path, sha256=sha) for path, sha in zip(source['paths'], source['sha256'], strict=True))
    sensitivity = compare(args.result, args.branch)
    rows = read_rows(args.result / 'screen.csv')
    for row in rows:
        version = sensitivity['primary_0.25m']['models'][row['model']]
        for key in ('short', 'full'):
            np.testing.assert_allclose(version[key]['agreement'], float(row[f'{key}_agreement']), atol=1e-12, rtol=0)
    check = verify_transform(results)
    write_json(args.result / 'sensitivity.json', dict(branches=sensitivity, tail_transform_check=check))
    plot(args.result, rows)
    print(check)


if __name__ == '__main__':
    main()
