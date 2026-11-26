"""Join diagnostic reward quality to independently controlled RL endpoints."""
from pathlib import Path

import numpy as np

from reward_benchmark import FAMILY
from reward_benchmark.common import digest, read_json, write_json
from reward_benchmark.metrics import spearman


def join(scores_path, rl_root, output):
    scores = read_json(scores_path)
    signature = scores.pop('signature')
    if scores.get('format') != FAMILY or digest(scores) != signature:
        raise ValueError('Invalid score report signature')
    candidates = {x['candidate']['id']: x for x in scores['candidates']}
    jobs = []
    for path in sorted(Path(rl_root).rglob('summary.json')):
        row = read_json(path)
        if row.get('format') != FAMILY or row.get('kind') != 'isolated_frozen_reward_rl':
            continue
        if row['candidate'] not in candidates:
            raise ValueError('RL job has a candidate absent from the score report')
        if row['roles']['reward']['sha256'] != candidates[row['candidate']]['candidate']['sha256']:
            raise ValueError('RL reward hash differs from scored reward')
        jobs.append((path, row))
    if not jobs:
        raise ValueError('No isolated RL results found')
    controls, pairs, budgets, modes = set(), set(), set(), set()
    for path, row in jobs:
        protocol = read_json(path.with_name('protocol.json'))
        signed = protocol.pop('signature')
        if digest(protocol) != signed or row['signature'] != signed:
            raise ValueError('RL protocol signature differs')
        if row['roles'] != protocol['roles'] or row['rl_seed'] != protocol['config']['seed']:
            raise ValueError('RL summary roles/seed differ from its signed protocol')
        if not row['complete'] or row['step'] != row['target_steps']:
            raise ValueError('Incomplete RL job cannot enter a fixed-budget comparison')
        if not row['rows'] or row['rows'][0]['step'] != 0 or row['rows'][-1]['step'] != row['target_steps']:
            raise ValueError('RL endpoint evaluation does not match its declared fixed budget')
        if 'settings' in scores and protocol['config']['gamma'] != scores['settings']['gamma']:
            raise ValueError('Scoring and RL discount factors differ')
        if not row['reference_unchanged'] or not row['reward_unchanged']:
            raise ValueError('Frozen RL role changed')
        settings = protocol['config'].copy()
        settings.pop('seed')
        controls.add(digest(dict(config=settings, initial=row['roles']['initial_actor']['sha256'],
            kl=row['roles']['kl_reference']['sha256'], train=protocol['train'], code=protocol['code_hashes'], runtime=protocol['runtime'])))
        budgets.add(row['target_steps']); modes.add(row['smoke'])
        pair = (row['candidate'], row['rl_seed'])
        if pair in pairs:
            raise ValueError('Duplicate reward/seed RL result')
        pairs.add(pair)
    if len(controls) != 1 or len(budgets) != 1 or len(modes) != 1:
        raise ValueError('RL controls, budgets or smoke modes differ; do not pool these results')
    aggregates = []
    for name, candidate in candidates.items():
        selected = [row for _, row in jobs if row['candidate'] == name]
        if not selected:
            continue
        item = dict(candidate=name, bc_updates=candidate['candidate']['updates'], bc_seed=candidate['candidate']['seed'],
                    rl_seeds=sorted(row['rl_seed'] for row in selected),
                    agreement=candidate['metrics']['true_return/all']['agreement'],
                    hard_agreement=candidate['metrics']['true_return/hard']['agreement'])
        for mode in ('deterministic', 'stochastic'):
            endpoints = [row['rows'][-1][mode]['mean_return'] for row in selected]
            baseline = [row['rows'][0][mode]['mean_return'] for row in selected]
            item[mode] = dict(mean_return=float(np.mean(endpoints)), seed_std=float(np.std(endpoints, ddof=1)) if len(endpoints) > 1 else None,
                              mean_delta_initial=float(np.mean(np.array(endpoints) - baseline)))
        aggregates.append(item)
    seed_sets = {tuple(row['rl_seeds']) for row in aggregates}
    complete_matrix = len(aggregates) == len(candidates) and len(seed_sets) == 1
    smoke = next(iter(modes))
    correlation = {}
    for mode in ('deterministic', 'stochastic'):
        valid = [a for a in aggregates if a['agreement'] is not None]
        correlation[mode] = (spearman([a['agreement'] for a in valid], [a[mode]['mean_return'] for a in valid])
                             if complete_matrix and not smoke else None)
    report = dict(format=FAMILY, kind='offline_to_rl_comparison', score_signature=signature, split=scores['split'],
                  smoke=smoke, complete_matrix=complete_matrix, rl_steps=next(iter(budgets)), rows=aggregates,
                  reward_accuracy_vs_rl_spearman=correlation,
                  interpretation='Smoke results only test wiring; no learning claim' if smoke else
                      'Descriptive candidate-level correlation; not independent-seed statistical proof; no checkpoint selection')
    output = Path(output)
    if output.exists():
        raise FileExistsError('Refusing to overwrite a report')
    write_json(output, report)
    return report
