"""Cross-score frozen factual trajectories without generating new actions."""
import csv
from pathlib import Path

import numpy as np
import torch

from reward_benchmark import FAMILY
from reward_benchmark.common import check, digest, load_bc, new_directory, verify_inputs, write_json
from reward_benchmark.metrics import evaluate_rows
from reward_benchmark.pool import load_pool


def discounted(values, gamma):
    values = np.asarray(values, float)
    return float(np.dot(np.power(gamma, np.arange(len(values))), values))


@torch.no_grad()
def score(config, pool_directory, output, split='dev', device='cpu', batch_size=4096):
    if split not in ('dev', 'test') or batch_size < 1:
        raise ValueError('Invalid scoring split/batch size')
    receipt = check(config, include_pool=False)
    manifest, arrays = load_pool(pool_directory)
    if (manifest['spec'] != receipt['spec'] or manifest['provenance']['train_ids'] != receipt['train_ids']
            or manifest['provenance']['source_dataset'] != receipt['source_dataset']):
        raise ValueError('Pool environment/training exclusions differ from candidates')
    output = new_directory(output)
    gamma = config['evaluation']['gamma']
    selected = [i for i, row in enumerate(manifest['rows']) if row['split'] == split]
    if len(selected) < 2:
        raise ValueError('At least two trajectories are needed in the requested split')
    results, table = [], []
    for candidate in receipt['candidates']:
        _, _, reward = load_bc(candidate['path'], device)
        scale = receipt['reward_definition']['external_scale']
        rows = []
        for i in selected:
            begin, end = arrays['offsets'][i:i+2]
            values = []
            for start in range(begin, end, batch_size):
                stop = min(start + batch_size, end)
                obs = torch.as_tensor(arrays['obs'][start:stop], device=device)
                # Crucial: actions are the immutable recorded actions, never this candidate's mode.
                actions = torch.as_tensor(arrays['actions'][start:stop], device=device)
                values.append(reward(obs, actions).flatten().cpu().numpy().astype(float) * scale)
            values = np.concatenate(values)
            if not np.isfinite(values).all():
                raise FloatingPointError('Nonfinite frozen reward scores')
            true = arrays['true_rewards'][begin:end]
            rows.append(dict(**manifest['rows'][i], true_return=float(true.sum()), true_discounted=discounted(true, gamma),
                learned_return=float(values.sum()), learned_discounted=discounted(values, gamma),
                reward_mean=float(values.mean()), reward_std=float(values.std()),
                reward_min=float(values.min()), reward_max=float(values.max())))
        settings = config['evaluation']
        metrics = evaluate_rows(rows, settings['min_gap'], settings['hard_gap'], settings['bootstrap'], settings['seed'])
        results.append(dict(candidate=candidate, metrics=metrics, trajectories=rows))
        primary, hard = metrics['true_return/all'], metrics['true_return/hard']
        table.append(dict(candidate=candidate['id'], bc_updates=candidate['updates'], bc_seed=candidate['seed'],
            trajectories=primary['trajectories'], pairs=primary['pairs'], agreement=primary['agreement'],
            ci_low=primary['ci95'][0] if primary['ci95'] else None, ci_high=primary['ci95'][1] if primary['ci95'] else None,
            hard_pairs=hard['pairs'], hard_agreement=hard['agreement'], spearman=primary['spearman'],
            macro_agreement=primary['macro_agreement'], aligned_agreement=metrics['true_discounted/all']['agreement']))
    report = dict(format=FAMILY, kind='cross_snapshot_scores', split=split, pool_signature=manifest['signature'],
                  settings=config['evaluation'], provenance=receipt, candidates=results,
                  selection='No checkpoint selection or gate; test scores must not be used for tuning',
                  objective='Primary labels: true undiscounted return; secondary: same-gamma true return. Predictions: discounted learned reward.')
    report['signature'] = digest(report)
    verify_inputs(receipt['inputs'])
    write_json(output / 'scores.json', report)
    with (output / 'summary.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    return table
