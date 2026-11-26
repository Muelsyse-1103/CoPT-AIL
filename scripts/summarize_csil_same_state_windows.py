"""Validate saved paired branches and summarize survival and action-score effects."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from reward_benchmark.common import read_json, verify_inputs, write_json
from scripts.diagnose_csil_same_state_windows import COMPONENTS, METRICS, MODELS


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def validate(protocol, paths, pairs):
    verify_inputs([protocol['script'], protocol['audit'], *protocol['inputs']])
    assert len(paths) == protocol['paths'] and len(pairs) == protocol['pairs']
    assert not any(row['truncated'] == 'True' for row in paths)
    grouped, max_error = defaultdict(list), 0.
    for row in paths:
        grouped[tuple(row[k] for k in ('anchor', 'window', 'repeat', 'candidate'))].append(row)
        for model in MODELS:
            score = float(row[f'{model}_window'])
            parts = sum(float(row[f'{model}_window_{name}']) for name in COMPONENTS)
            max_error = max(max_error, abs(score - parts))
            assert abs(score - parts) < 2e-5
            for value in protocol['absorbing_continuations']:
                observed = float(row[f'{model}_full_abs{-value}']) - float(row[f'{model}_full_shared_kl'])
                expected = protocol['gamma'] ** int(row['steps']) * value * (row['terminated'] == 'True')
                assert abs(observed - expected) < 1e-10
    for a, b in grouped.values():
        assert a['continuation'] != b['continuation'] and a['survive_window'] == b['survive_window']
        for key in a:
            if key.startswith(('bc4000_window', 'bc400_window', 'window_')):
                np.testing.assert_allclose(float(a[key]), float(b[key]), rtol=1e-6, atol=2e-6)
    return dict(paths=len(paths), pairs=len(pairs), identical_prefixes=len(grouped), max_component_error=max_error,
                terminal_corrections_checked=len(paths) * len(MODELS) * len(protocol['absorbing_continuations']))


def scores(rows, name):
    if name.endswith(('without_jacobian', 'without_tail')):
        model, _, modifier = name.partition('_window_')
        component = {'without_jacobian': 'jacobian', 'without_tail': 'tail_correction'}[modifier]
        return np.array([float(r[f'{model}_window']) - float(r[f'{model}_window_residual_{component}']) for r in rows])
    return np.array([float(r[name]) for r in rows])


def agreement(rows, model, metric, displacement_gap):
    if metric.startswith('window'):
        rows = [r for r in rows if r['both_complete_window'] == 'True']
    if not rows:
        return None
    physical = np.array([float(r['delta_displacement']) for r in rows])
    winner = np.sign(physical) if rows[0]['status'] == 'both_survive' else np.array([int(r['winner']) for r in rows])
    if rows[0]['status'] == 'both_survive':
        assert np.all(np.abs(physical) >= displacement_gap)
    signed = scores(rows, f'{model}_{metric}') * winner
    success = (signed > 1e-8) + .5 * (np.abs(signed) <= 1e-8)
    seeds = np.array([int(r['reset_seed']) for r in rows])
    means = np.array([success[seeds == seed].mean() for seed in np.unique(seeds)])
    rng = np.random.default_rng(2625)
    ci = np.quantile(rng.choice(means, (4000, len(means)), replace=True).mean(axis=1), [.025, .975])
    return dict(n=len(success), seeds=len(means), weighted_pairs=float(success.mean()), seed_mean=float(means.mean()),
                ci95=ci.tolist(), wrong=int(np.sum(signed < -1e-8)), ties=int(np.sum(np.abs(signed) <= 1e-8)))


def compare(pairs, status, threshold, partition):
    valid = [r for r in pairs if r['status'] == status and (
        abs(float(r['delta_displacement'])) >= threshold if status == 'both_survive' else int(r['winner']) != 0)]
    selected = {'all': valid, 'excluding_greedy': [r for r in valid if all(
        not r[side].startswith('max_') for side in ('left', 'right'))]}
    for k, tail in partition:
        selected[f'k{k}_{tail}'] = [r for r in valid if (r['window'], r['continuation']) == (str(k), tail)]
    for high in ('high4000', 'high400'):
        for other in ('bc_mean', 'bc_sample', 'low400', 'max_bc4000', 'max_bc400'):
            selected[f'{high}_vs_{other}'] = [r for r in valid if {r['left'], r['right']} == {high, other}]
    return {name: {m: {key: agreement(rows, m, key, threshold) for key in (
        *METRICS, 'window_without_jacobian', 'window_without_tail')} for m in MODELS}
            for name, rows in selected.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    args = parser.parse_args()
    root = args.result
    protocol = read_json(root / 'protocol.json')
    paths, pairs = read_rows(root / 'paths.csv'), read_rows(root / 'pairs.csv')
    validations = validate(protocol, paths, pairs)
    partition = [(k, tail) for k in protocol['windows'] for tail in protocol['continuation_policies']]
    strata = Counter((r['window'], r['continuation'], r['status']) for r in pairs)
    threshold = protocol['displacement_gap']
    summary = dict(validations=validations, counts=dict(Counter(r['status'] for r in pairs)),
                   partition_counts=[dict(window=int(k), continuation=t, status=s, n=n)
                                     for (k, t, s), n in sorted(strata.items())],
                   comparisons={status: compare(pairs, status, threshold, partition)
                                for status in ('both_survive', 'one_terminates')},
                   smaller_displacement_gap={str(gap): compare(pairs, 'both_survive', gap, partition)
                                             for gap in (.05, .10)}, paths_by_candidate={})
    for name in protocol['candidates']:
        rows = [r for r in paths if r['candidate'] == name]
        summary['paths_by_candidate'][name] = dict(n=len(rows),
            survive=float(np.mean([r['survive_horizon'] == 'True' for r in rows])),
            window_survive=float(np.mean([r['survive_window'] == 'True' for r in rows])),
            saturation=float(np.mean([float(r['window_saturation_fraction']) for r in rows])),
            tail=float(np.mean([float(r['window_tail_fraction']) for r in rows])),
            displacement=float(np.mean([float(r['displacement']) for r in rows])))
    write_json(root / 'summary.json', summary)
    print(validations)


if __name__ == '__main__':
    main()
