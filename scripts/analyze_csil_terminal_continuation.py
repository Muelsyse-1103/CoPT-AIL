"""Verify the paired terminal-continuation runs and assemble their evaluation report."""

import argparse
import csv
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch

from agent.coherent import Replay
from reward_benchmark.common import code_hashes, digest, read_json, verify_inputs, write_json
from wrappers.fixed_bc_wrapper import module_digest
from csil_reference.experiment import load_checkpoint


ARMS = ('zero', 'absorbing')
SEEDS = (0, 1, 2)
STEPS = (30000, 35000, 40000, 45000, 50000)
MODES = ('deterministic', 'stochastic')
METRICS = ('return_mean', 'forward_mean', 'forward_per_step', 'survive_mean', 'length_mean', 'fall_by_50', 'healthy_full')
ADDITIONAL_METRICS = {'forward_per_step', 'survive_mean'}
LABELS = {'zero': 'Zero continuation', 'absorbing': 'Absorbing continuation'}


def output_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(episodes):
    return dict(return_mean=float(np.mean([e['true_return'] for e in episodes])),
                forward_mean=float(np.mean([e['forward'] for e in episodes])),
                forward_per_step=float(np.mean([e['forward'] / e['length'] for e in episodes])),
                survive_mean=float(np.mean([e['survive'] for e in episodes])),
                length_mean=float(np.mean([e['length'] for e in episodes])),
                fall_by_50=float(np.mean([e['terminated'] and e['length'] <= 50 for e in episodes])),
                healthy_full=float(np.mean([e['length'] == 1000 and not e['terminated'] for e in episodes])))


def check_jobs(root, historical):
    published = read_json(historical / 'plan.json')
    assert code_hashes() == published['code_hashes']
    records, protocols, jobs, bitwise_controls = {}, {}, {}, {}
    for arm, seed in product(ARMS, SEEDS):
        directory = root / 'jobs' / arm / f's{seed}'
        p, s = [read_json(directory / name) for name in ('protocol.json', 'summary.json')]
        assert p['signature'] == s['signature'] == digest({k: v for k, v in p.items() if k != 'signature'})
        verify_inputs([*p['origin'].values(), *p['roles'].values(), p['script'], p['backing_data']])
        assert p['origin'] == published['jobs']['bc4000'][str(seed)]
        assert p['start'] == 30000 and p['target'] == 50000 and p['interval'] == 5000 and not p['smoke']
        assert p['eval_seed'] == 76000 and p['eval_count'] == 12 and p['first_reset'] == 330000 + seed
        assert p['arm'] == arm and p['seed'] == seed and p['backing_data']['episode_ids'] == [987]
        assert p['gamma'] == .99 and p['absorbing_reward'] == (0. if arm == 'zero' else -1.)
        assert s['step'] == 50000 and s['complete'] and s['updates'] == p['update_start'] + 20000
        assert s['replay_size'] == 50000 and [row['step'] for row in s['rows']] == list(STEPS)
        assert s['target_check'] == ([0.] * 4 if arm == 'zero' else [0., -99., 0., -99.])
        prior = read_json(p['origin']['summary.json']['path'])
        assert s['reward_digest'] == prior['reward_digest'] and s['reference_digest'] == prior['reference_digest']
        _, _, reward = load_checkpoint(p['roles']['reward']['path'])
        assert module_digest(reward) == s['reward_digest']
        for step in STEPS[1:]:
            path = directory / f'checkpoint_u{step}.pt'
            state = torch.load(path, weights_only=False, map_location='cpu')
            learner = state['learner']
            assert state['step'] == step and state['signature'] == p['signature']
            assert state['rows'] == [row for row in s['rows'] if row['step'] <= step]
            assert state['replay']['size'] == step and set(state['replay']['arrays']) == set(Replay.FIELDS)
            assert learner['updates'] == p['update_start'] + step - p['start']
            for name in ('actor_optimizer', 'critic_optimizer'):
                assert learner[name]['state']
            reward.load_state_dict(learner['reward'], strict=True)
            assert module_digest(reward) == s['reward_digest']
            assert set(state['simulator']) == {'integration', 'elapsed_steps', 'rng', 'obs'}
            if arm == 'zero':
                previous = historical / 'jobs' / 'bc4000' / f's{seed}' / f'policy_u{step}.pt'
                recorded = torch.load(previous, weights_only=True, map_location='cpu')
                assert recorded['step'] == step and recorded['roles'] == p['roles']
                assert recorded['actor'].keys() == learner['actor'].keys()
                bitwise_controls[f's{seed}_{step}'] = all(
                    torch.equal(tensor, recorded['actor'][key]) for key, tensor in learner['actor'].items())
        final = torch.load(directory / 'last.pt', weights_only=False, map_location='cpu')
        assert final['step'] == 50000 and final['signature'] == p['signature'] and final['rows'] == s['rows']
        assert all(torch.equal(param, final['learner']['actor'][key]) for key, param in learner['actor'].items())
        for row, mode in product(s['rows'], MODES):
            value = row[mode]
            assert [e['seed'] for e in value['episodes']] == list(range(p['eval_seed'], p['eval_seed'] + p['eval_count']))
            calculated = metrics(value['episodes'])
            for key in calculated.keys() - ADDITIONAL_METRICS:
                assert np.isclose(calculated[key], value[key], atol=1e-12, rtol=1e-12)
            records[arm, seed, row['step'], mode] = calculated
        protocols[arm, seed], jobs[arm, seed] = p, s
    for seed in SEEDS:
        excluded = {'arm', 'absorbing_reward', 'signature'}
        assert {k:v for k,v in protocols['zero', seed].items() if k not in excluded} == {
                 k:v for k,v in protocols['absorbing', seed].items() if k not in excluded}
        assert jobs['zero', seed]['rows'][0] == jobs['absorbing', seed]['rows'][0]
    return records, bitwise_controls


def historical_drift(records, folder):
    errors = {metric: [] for metric in METRICS if metric not in ADDITIONAL_METRICS}
    with (folder / 'endpoints_by_seed.csv').open(newline='', encoding='utf-8-sig') as handle:
        rows = [r for r in csv.DictReader(handle) if r['arm'] == 'bc4000']
    assert len(rows) == len(SEEDS) * len(STEPS) * len(MODES)
    for r in rows:
        scored = records['zero', int(r['seed']), int(r['step']), r['mode']]
        for key in errors:
            errors[key].append(abs(scored[key] - float(r[key])))
    return {key: max(deltas) for key, deltas in errors.items()}


def paired_values(records, mode, key, step):
    return np.array([records['absorbing', seed, step, mode][key] - records['zero', seed, step, mode][key]
                     for seed in SEEDS])


def plot(records, folder):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'axes.titlesize': 11})
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 8.3), layout='constrained')
    panels = (('return_mean', 'Stochastic true return'), ('forward_mean', 'Stochastic forward reward'),
              ('healthy_full', 'Healthy full episodes'))
    x = np.array(STEPS) / 1000
    for i, (key, title) in enumerate(panels):
        levels, change = axes[i]
        for arm, color, marker in zip(ARMS, ('#0072B2', '#D55E00'), ('o', 's')):
            values = np.array([[records[arm, seed, step, 'stochastic'][key] for step in STEPS] for seed in SEEDS])
            levels.plot(x, values.mean(axis=0), color=color, marker=marker, label=LABELS[arm], linewidth=2)
        differences = np.array([paired_values(records, 'stochastic', key, step) for step in STEPS])
        change.axhline(0, color='#727272', linewidth=.8, alpha=.7)
        for seed, color, style in zip(SEEDS, ('#0173B2', '#DE8F05', '#029E73'), ('-', '--', ':')):
            change.plot(x, differences[:, seed], color=color, linestyle=style, marker='.', label=f'Seed {seed}')
        change.plot(x, differences.mean(axis=1), color='#222222', linewidth=2, marker='o', label='Paired mean')
        levels.set_title(title, loc='left')
        change.set_title('Paired difference', loc='left')
        if key == 'healthy_full':
            levels.yaxis.set_major_formatter(PercentFormatter(1))
            change.yaxis.set_major_formatter(PercentFormatter(1))
            levels.set_ylim(-.03, 1.03)
        for ax in (levels, change):
            ax.set_xticks(x)
            ax.grid(axis='y', alpha=.2)
            if i == len(panels) - 1:
                ax.set_xlabel('Online environment steps (thousands)')
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 1].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle('Single expert episode 987 · Paired restart at 30k', fontsize=14)
    for extension in ('png', 'svg'):
        fig.savefig(folder / f'paired_curves.{extension}', dpi=180)
    plt.close(fig)


def analyze(root, historical):
    torch.set_num_threads(1)
    records, bitwise_controls = check_jobs(root, historical)
    drift = historical_drift(records, historical)
    rows = [dict(arm=arm, seed=seed, step=step, mode=mode, **row) for (arm, seed, step, mode), row in records.items()]
    output_csv(root / 'evaluations.csv', rows)
    deltas = []
    late = []
    for seed, mode in product(SEEDS, MODES):
        for step in STEPS:
            deltas.append(dict(seed=seed, step=step, mode=mode, **{
                key: float(records['absorbing', seed, step, mode][key] - records['zero', seed, step, mode][key]) for key in METRICS}))
        late.append(dict(seed=seed, mode=mode, **{key: float(np.mean([
            records['absorbing', seed, step, mode][key] - records['zero', seed, step, mode][key]
            for step in STEPS[1:]])) for key in METRICS}))
    output_csv(root / 'paired_deltas.csv', deltas)
    output_csv(root / 'paired_late_average.csv', late)
    aggregate = [dict(arm=arm, step=step, mode=mode, **{
        key: float(np.mean([records[arm, seed, step, mode][key] for seed in SEEDS])) for key in METRICS})
        for arm, step, mode in product(ARMS, STEPS, MODES)]
    write_json(root / 'results.json', dict(historical_zero_max_absolute_drift=drift, added_environment_steps=120000,
        paired_seeds=len(SEEDS), episodes=len(rows) * 12, checkpoints_checked=24, aggregate=aggregate,
        bitwise_control_actor_match=bitwise_controls, paired_late_average=late))
    plot(records, root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--historical', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.run, args.historical)
