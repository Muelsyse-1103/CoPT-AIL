"""Verify the three BC2750 training runs and compare with BC4000 on common resets."""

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
from csil_reference.experiment import load_checkpoint
from reward_benchmark.common import code_hashes, digest, read_json, verify_inputs, write_json
from scripts.analyze_csil_terminal_continuation import ADDITIONAL_METRICS, METRICS, MODES, SEEDS, metrics, output_csv
from wrappers.fixed_bc_wrapper import module_digest


STEPS = tuple(range(0, 60001, 5000))
COMMON_STEPS = (30000, 35000, 40000, 45000, 50000)
COMPARE_STEPS = COMMON_STEPS[1:]
LATE_STEPS = (50000, 55000, 60000)


def verified_rows(folder, historical):
    old = read_json(historical / 'plan.json')
    assert code_hashes() == old['code_hashes']
    receipt = read_json(historical / 'verification.json')
    assert receipt['verified'] and receipt['plan'] == old['signature']
    endpoint_record, = [row for row in receipt['outputs'] if Path(row['path']).name == 'endpoints_by_seed.csv']
    verify_inputs([endpoint_record])
    records, starts = {}, []
    for seed in SEEDS:
        root = folder / 'jobs' / f's{seed}'
        protocol = read_json(root / 'protocol.json')
        summary = read_json(root / 'summary.json')
        source = old['jobs']['bc4000'][str(seed)]
        verify_inputs([*source.values(), *protocol['roles'].values(), protocol['screen'], protocol['script'], protocol['expert']])
        origin, old_protocol = [read_json(source[name]['path']) for name in ('summary.json', 'protocol.json')]
        assert protocol['historical_plan'] == old['signature'] and protocol['historical_recipe'] == old_protocol['native']
        assert {k: v for k, v in protocol['roles'].items() if k != 'reward'} == {
            k: v for k, v in old_protocol['roles'].items() if k != 'reward'}
        assert protocol['roles']['reward'] != old_protocol['roles']['reward']
        assert protocol['expert']['episode_ids'] == [987] and protocol['expert']['transitions'] == 1000
        assert protocol['simulator_resets'] == [dict(step=step, seed=300000 + step + seed) for step in (0, 30000)]
        assert protocol['eval_count'] == 12 and protocol['eval_seed'] == 76000 and not protocol['smoke']
        assert protocol['signature'] == summary['signature'] == digest({k: v for k, v in protocol.items() if k != 'signature'})
        assert summary['complete'] and summary['replay_size'] == summary['step'] == protocol['use_steps'] == 60000
        assert summary['updates'] == 58977 and [row['step'] for row in summary['rows']] == list(STEPS)
        for key in ('initial_actor_digest', 'initial_critic_digest', 'reference_digest'):
            assert summary[key] == origin[key]
        starts.append(summary['rows'][0])
        state, _, reward = load_checkpoint(protocol['roles']['reward']['path'])
        assert state['pretraining']['updates'] == 2750 and module_digest(reward) == summary['reward_digest']
        for step in STEPS[1:]:
            saved = torch.load(root / f'checkpoint_u{step}.pt', map_location='cpu', weights_only=False)
            assert saved['step'] == step and saved['signature'] == protocol['signature'] and saved['replay']['size'] == step
            assert saved['rows'][-1]['step'] == step and set(saved['replay']['arrays']) == set(Replay.FIELDS)
            assert saved['learner']['updates'] == step - 1023
            assert set(saved['simulator']) == {'integration', 'elapsed_steps', 'rng', 'obs'}
            reward.load_state_dict(saved['learner']['reward'], strict=True)
            assert module_digest(reward) == summary['reward_digest']
        last = torch.load(root / 'last.pt', map_location='cpu', weights_only=False)
        assert last['step'] == 60000 and last['signature'] == protocol['signature'] and last['rows'] == summary['rows']
        assert all(torch.equal(param, last['learner']['actor'][key]) for key, param in saved['learner']['actor'].items())
        for row, mode in product(summary['rows'], MODES):
            episodes = row[mode]['episodes']
            assert [e['seed'] for e in episodes] == list(range(76000, 76012))
            computed = metrics(episodes)
            for key in computed.keys() - ADDITIONAL_METRICS:
                np.testing.assert_allclose(row[mode][key], computed[key], atol=1e-12, rtol=1e-12)
            records['bc2750', seed, row['step'], mode] = computed
    assert starts[0] == starts[1] == starts[2]
    with (historical / 'endpoints_by_seed.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['arm'] == 'bc4000':
                records['bc4000', int(row['seed']), int(row['step']), row['mode']] = {
                    key: float(row[key]) for key in METRICS if key not in ADDITIONAL_METRICS}
    assert sum(key[0] == 'bc4000' for key in records) == 30
    return records


def average(records, source, steps, mode, metric, seeds=SEEDS):
    return float(np.mean([records[source, seed, step, mode][metric] for seed, step in product(seeds, steps)]))


def plot(folder, data):
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), layout='constrained')
    for ax, (title, mode, metric) in zip(axes.flat, (
        ('Deterministic true return', 'deterministic', 'return_mean'),
        ('Stochastic true return', 'stochastic', 'return_mean'),
        ('Stochastic forward reward', 'stochastic', 'forward_mean'),
        ('Stochastic healthy full episodes', 'stochastic', 'healthy_full'),
    ), strict=True):
        for name, color, ticks, style in (('bc2750', '#0072B2', STEPS, '-'), ('bc4000', '#D55E00', COMMON_STEPS, '--')):
            y = np.array([[data[name, s, t, mode][metric] for t in ticks] for s in SEEDS])
            x = np.array(ticks) / 1000
            mean, sd = y.mean(0), y.std(0, ddof=1)
            low, high = mean - sd, mean + sd
            if metric == 'healthy_full':
                low, high = np.maximum(0, low), np.minimum(1, high)
                ax.set_ylim(-.025, 1.025)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.plot(x, mean, linestyle=style, color=color, marker='o', ms=4,
                    label='BC2750 reward' if name == 'bc2750' else 'Historical BC4000 reward')
            ax.fill_between(x, low, high, color=color, alpha=.10)
        ax.axvline(30, color='#555555', linewidth=.7, alpha=.5)
        ax.set(title=title, xlabel='Online environment steps (thousands)', xticks=range(0, 61, 10))
        ax.grid(axis='y', alpha=.18)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle('One expert episode · Common BC4000 actor and KL reference · Mean ± seed SD', fontsize=13)
    for ext in ('png', 'svg'):
        fig.savefig(folder / f'learning_curves.{ext}', dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True, layout='constrained')
    for seed, ax in zip(SEEDS, axes, strict=True):
        for name, color, ticks, style in (('bc2750', '#0072B2', STEPS, '-'), ('bc4000', '#D55E00', COMMON_STEPS, '--')):
            ax.plot(np.array(ticks)/1000, [data[name, seed, t, 'stochastic']['return_mean'] for t in ticks],
                    color=color, linestyle=style, marker='o', ms=3, label=name.upper())
        ax.axvline(30, color='#666666', lw=.7)
        ax.set(title=f'RL seed {seed}', xlabel='Online steps (thousands)')
        ax.grid(axis='y', alpha=.18)
    axes[0].set_ylabel('Stochastic true return')
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(folder / 'stochastic_by_seed.png', dpi=170)
    plt.close(fig)


def report(folder, records):
    grouped = {}
    for step in STEPS:
        grouped[str(step)] = {mode: {key: average(records, 'bc2750', (step,), mode, key) for key in METRICS}
                              for mode in MODES}
    matched_keys = ('return_mean', 'forward_mean', 'length_mean', 'fall_by_50', 'healthy_full')
    paired = []
    for seed, mode, step in product(SEEDS, MODES, COMMON_STEPS):
        v, u = (records[name, seed, step, mode] for name in ('bc2750', 'bc4000'))
        paired.append(dict(seed=seed, mode=mode, step=step, **{key: v[key] - u[key] for key in matched_keys}))
    late_mean = {mode: {key: average(records, 'bc2750', LATE_STEPS, mode, key) for key in METRICS} for mode in MODES}
    shared = {mode: {name: {key: average(records, name, COMPARE_STEPS, mode, key) for key in matched_keys}
                     for name in ('bc2750', 'bc4000')} for mode in MODES}
    write_json(folder / 'results.json', dict(episode=987, reward_bc_updates=2750, rl_environment_steps_per_seed=60000,
        seeds=SEEDS, raw_evaluation_episodes=len(STEPS)*len(SEEDS)*len(MODES)*12,
        aggregate=grouped, common_35k_to_50k_average=shared, bc2750_50k_55k_60k_average=late_mean))
    keys = ('source', 'seed', 'step', 'mode', *METRICS)
    rows = [dict(source=name, seed=seed, step=t, mode=mode, **{k: value.get(k) for k in METRICS})
            for (name, seed, t, mode), value in records.items()]
    assert set(rows[0]) == set(keys)
    output_csv(folder / 'evaluations.csv', rows)
    output_csv(folder / 'paired_deltas.csv', paired)
    plot(folder, records)

    out = ['# Hopper-v5 使用 BC2750 冻结奖励的 60k RL', '',
           '三个配对 RL seed 从在线 0 步各训练到 60k。唯一专家训练数据是 episode 987。',
           'actor 起点和 KL 参考来自 BC4000。随机 critic 初始化与历史运行匹配，各自使用指定冻结奖励完成 5,000 次专家 SARSA 预训。',
           '在线 batch 512，经验与专家各占一半，1,024 步后每步更新一次。actor 学习率 `1e-4`，critic `3e-4`，`β/α=0.01`，`γ=0.99`。',
           '使用原零终止续值和正常的时间截断 bootstrap。只在 30k 按历史协议重置在线环境一次。真实环境奖励用于评估。', '',
           '## 固定节点复评', '',
           '每个点在共同初态 76000–76011 上复评。每种执行方式每点 36 回合。总回报和前进分分别是环境回合总分和其中的前进分量。', '',
           '| 环境步 | BC2750 确定性总回报 | BC2750 随机总回报 | 随机前进分 | 随机健康跑满 | BC4000 随机总回报 |',
           '|---:|---:|---:|---:|---:|---:|']
    for step in STEPS:
        d, s = [grouped[str(step)][mode] for mode in MODES]
        control = f"{average(records, 'bc4000', (step,), 'stochastic', 'return_mean'):.1f}" if step in COMMON_STEPS else '—'
        out.append(f"| {step/1000:g}k | {d['return_mean']:.1f} | {s['return_mean']:.1f} | {s['forward_mean']:.1f} | "
                   f"{round(s['healthy_full']*36)}/36 | {control} |")
    out.extend(['', '![训练曲线](learning_curves.png)', '', '## 匹配预算的对照', '',
                '| 随机指标，35k–50k 四点等权 | BC4000 | BC2750 |', '|---|---:|---:|'])
    for key, title in (('return_mean', '真实总回报'), ('forward_mean', '前进分'), ('length_mean', '回合步数'),
                       ('fall_by_50', '50 步内摔倒率'), ('healthy_full', '健康跑满率')):
        left, right = [shared['stochastic'][name][key] for name in ('bc4000', 'bc2750')]
        out.append(f'| {title} | {left:.1%} | {right:.1%} |' if key in ('fall_by_50', 'healthy_full')
                   else f'| {title} | {left:.1f} | {right:.1f} |')
    out.extend(['', '![逐 seed 随机真实回报](stochastic_by_seed.png)', '',
                'BC4000 历史对照采用 30k–50k 已有的共同初态复评。55k 和 60k 的数据仅来自 BC2750。',
                '已核对三个训练 seed、36 个在线完整 checkpoint，以及全部 936 个评估回合。', '',
                '[逐 seed 评估](evaluations.csv) · [配对差值](paired_deltas.csv) · [汇总数据](results.json) · [训练脚本](../../scripts/run_csil_bc2750_rl.py)'])
    (folder / 'REPORT.zh-CN.md').write_text('\n'.join(out) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--historical', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report(args.run, verified_rows(args.run, args.historical))
