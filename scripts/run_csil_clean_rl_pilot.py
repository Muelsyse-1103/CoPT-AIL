"""Paired soft-RL pilot from existing clean-five-demo BC checkpoints.

Defaults: C3@4000, seeds 0/1, fixed_aligned versus refine_aligned, 20k steps.
No BC training, implicit checkpoint selection, or changes to fingerprinted sources.
"""
import argparse
from dataclasses import asdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from omegaconf import OmegaConf
import torch

from csil_reference import experiment as engine
from csil_reference import reward_gate as gate
from csil_reference import suite
from csil_reference.models import build_actor
from dataset.bc_dataset import file_digest
from module.coherent import gaussian_kl
from scripts import csil_experiment as shared
from wrappers.fixed_bc_wrapper import module_digest

FAMILY = 'csil-clean-five-rl-pilot-v1'
CASES = ('fixed_aligned', 'refine_aligned')
DEFAULT_PROBE = ROOT / 'artifacts/csil_clean_demo_probe_20261104'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['check', 'run', 'report'], default='check')
    p.add_argument('--output', type=Path)
    p.add_argument('--source-root', type=Path, default=DEFAULT_PROBE / 'jobs/clean_d5')
    p.add_argument('--expert', type=Path, default=DEFAULT_PROBE / 'data/Hopper-v5_clean5.npz')
    p.add_argument('--holdout', type=Path, default=ROOT / 'experts/bc_demo_count_20261028/Hopper-v5_holdout10.npz')
    p.add_argument('--source-updates', type=int, default=4000)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    p.add_argument('--cases', choices=CASES, nargs='+', default=list(CASES))
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--eval-every', type=int, default=5000)
    p.add_argument('--eval-episodes', type=int, default=10)
    p.add_argument('--eval-seed', type=int, default=20000)
    p.add_argument('--critic-pretrain', type=int, default=5000)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--stop-after', type=int, help='Pause each job at this step without changing its total budget')
    p.add_argument('--smoke', action='store_true', help='Explicit 8-step wiring test, never a performance result')
    p.add_argument('--allow-smoke-data', action='store_true', help='Permit synthetic fixtures in smoke mode only')
    return p


def validate(args):
    if args.smoke:
        args.steps, args.eval_every, args.eval_episodes, args.critic_pretrain = 8, 4, 1, 2
    if args.output is None:
        args.output = ROOT / ('runs/csil_clean_rl_pilot_20261109' + ('_smoke' if args.smoke else ''))
    for name in ('output', 'source_root', 'expert', 'holdout'):
        setattr(args, name, getattr(args, name).resolve())
    if args.output == args.source_root or args.source_root in args.output.parents:
        raise ValueError('RL output must be separate from BC sources')
    if args.allow_smoke_data and not args.smoke:
        raise ValueError('Synthetic data are allowed only with --smoke')
    for name in ('seeds', 'cases'):
        values = getattr(args, name)
        if not values or len(values) != len(set(values)):
            raise ValueError(f'{name} must be nonempty and unique')
    if min(args.seeds) < 0 or max(args.seeds) >= 2**32:
        raise ValueError('Seeds must be uint32')
    if min(args.source_updates, args.steps, args.eval_every, args.eval_episodes, args.threads) < 1:
        raise ValueError('Budgets, episodes and threads must be positive')
    if args.critic_pretrain < 0 or args.eval_seed < 0:
        raise ValueError('Invalid critic pretraining budget or evaluation seed')
    if args.stop_after is not None and not 1 <= args.stop_after <= args.steps:
        raise ValueError('--stop-after must lie between 1 and --steps')
    if gate.FORMAT != 'copt-csil-reference-reward-gate-v2':
        raise ValueError('This pilot requires the matched-action v2 reward gate')


def clean_data(path, spec, allow_smoke):
    with np.load(path, allow_pickle=False) as z:
        ids = z['episode_id']
        metadata = json.loads(str(z['metadata_json'].item()))
        if metadata.get('quality') != 'minari_expert' and not (
                allow_smoke and metadata.get('quality') == 'smoke_random'):
            raise ValueError('Expected Minari expert data')
        unique = np.unique(ids)
        if len(unique) != 5:
            raise ValueError('This paired pilot requires exactly five demonstrations')
        for episode in unique:
            idx = np.flatnonzero(ids == episode)
            if (len(idx) != spec['max_episode_steps'] or z['terminated'][idx].any()
                    or not bool(z['truncated'][idx[-1]].item())):
                raise ValueError(f'Expert episode {episode} is not a full nonterminal trajectory')


def job_cfg(state, args, case):
    cfg = OmegaConf.create(state['config'])
    cfg.expert.path, cfg.holdout = str(args.expert), str(args.holdout)
    cfg.expert.demos, cfg.expert.allow_smoke = 5, args.allow_smoke_data
    cfg.device, cfg.torch_threads = args.device, args.threads
    cfg.rl.checkpoint_update, cfg.rl.steps = args.source_updates, args.steps
    cfg.rl.warm_start, cfg.rl.regularizer = True, 'bc_kl'
    cfg.reference.critic_kind, cfg.reference.kl_estimator = 'acme_single', 'sampled'
    cfg.reference.target_value_bound, cfg.reference.reset_critic_optimizer = True, True
    cfg.reference.reward_optimizer, cfg.reference.critic_pretrain_lr = 'sgd', .0001
    cfg.rl.double_q, cfg.rl.critic_layer_norm, cfg.rl.batch_size = False, False, 512
    cfg.rl.critic_pretrain = args.critic_pretrain
    cfg.rl.log_every = 1 if args.smoke else 1000
    cfg.rl.checkpoint_every = args.eval_every
    cfg.eval.interval, cfg.eval.episodes, cfg.eval.seed = args.eval_every, args.eval_episodes, args.eval_seed
    for key, value in suite.RL_CASES[case].items():
        OmegaConf.update(cfg, key, value, merge=False)
    if args.smoke:
        cfg.rl.batch_size, cfg.train.batch, cfg.rl.critic_hidden_dim = 16, 16, 16
        cfg.rl.learn_after, cfg.rl.replay_capacity, cfg.rl.freeze_check_every = 1, 64, 1
    return cfg


def preflight(args):
    hashes = {p: file_digest(ROOT / p) for p in engine.SOURCES}
    sources, jobs = {}, []
    for seed in args.seeds:
        checkpoint = args.source_root / f's{seed}' / f'bc_u{args.source_updates}.pt'
        state, _, _ = engine.load_checkpoint(checkpoint)
        if state['training_stage'] != 'bc' or state['pretraining']['updates'] != args.source_updates:
            raise ValueError('Source must be a BC checkpoint at the declared fixed budget')
        if state['config']['seed'] != seed or state['config']['expert']['demos'] != 5:
            raise ValueError('Source seed or demonstration count mismatch')
        protocol_path = checkpoint.parent / 'protocol.json'
        source_protocol = read(protocol_path)['protocol']
        if source_protocol['sources'] != hashes:
            changed = [p for p in hashes if source_protocol['sources'].get(p) != hashes[p]]
            raise ValueError('BC training source fingerprints differ: ' + ', '.join(changed))
        gate.declared_holdout(checkpoint, args.holdout)
        clean_data(args.expert, state['spec'], args.allow_smoke_data)
        provenance = state['pretraining']['provenance']
        if provenance['sha256'] != file_digest(args.expert):
            raise ValueError('Expert file differs from the BC source data')
        info = dict(seed=seed, checkpoint=str(checkpoint), sha256=file_digest(checkpoint),
            protocol=str(protocol_path), protocol_sha256=file_digest(protocol_path),
            actor_digest=state['pretraining']['actor_after'], episode_ids=provenance['episode_ids'])
        sources[str(seed)] = info
        for case in args.cases:
            prepared = engine.prepare(job_cfg(state, args, case))
            selected = prepared[2]['provenance']
            if set(selected['episode_ids']) != set(provenance['episode_ids']):
                raise ValueError('RL demonstration selection differs from its BC source')
            # engine.train_rl hashes the concatenated strings, rather than their JSON encoding.
            signature = hashlib.sha256((prepared[-1]['signature'] + info['sha256']).encode()).hexdigest()
            jobs.append(dict(seed=seed, case=case, directory=f'rl/{case}/s{seed}',
                signature=signature, prepared=prepared))
    settings = gate.GateSettings(episodes=2, min_pairs=1) if args.smoke else gate.GateSettings()
    contract = dict(family=FAMILY, mode='smoke' if args.smoke else 'pilot',
        source_updates=args.source_updates, seeds=args.seeds, cases=args.cases,
        sources=sources, expert=dict(path=str(args.expert), sha256=file_digest(args.expert)),
        holdout=dict(path=str(args.holdout), sha256=file_digest(args.holdout)),
        gate=dict(format=gate.FORMAT, settings=asdict(settings)),
        jobs=[{k: v for k, v in job.items() if k != 'prepared'} for job in jobs],
        source_hashes=hashes, runner_sha256=file_digest(Path(__file__)),
        gate_code_sha256=file_digest(ROOT / 'csil_reference/reward_gate.py'),
        steps=args.steps, eval_every=args.eval_every, eval_episodes=args.eval_episodes,
        eval_seed=args.eval_seed, critic_pretrain=args.critic_pretrain,
        note='True reward is evaluation-only; fixed endpoint, no best-checkpoint selection.')
    return dict(contract=contract, signature=digest(contract)), jobs, settings


def run_gate(plan, args, settings):
    sources = {}
    for seed, source in plan['contract']['sources'].items():
        sources[seed] = gate.gate_source(source['checkpoint'], args.holdout, settings, args.allow_smoke_data)
    return dict(format=gate.FORMAT, signature=plan['signature'], settings=asdict(settings),
        passed=all(s['status'] == 'passed' for s in sources.values()), sources=sources)


def validate_gate(report, plan, settings):
    if (report.get('signature') != plan['signature'] or report.get('format') != gate.FORMAT
            or report.get('settings') != asdict(settings)
            or set(report.get('sources', {})) != set(plan['contract']['sources'])):
        raise ValueError('Cached gate signature/version/settings mismatch')
    for seed, row in report['sources'].items():
        source = plan['contract']['sources'][seed]
        if (row['checkpoint_sha256'] != source['sha256']
                or row['holdout']['sha256'] != plan['contract']['holdout']['sha256']
                or set(row['comparisons']) != {'state', 'stochastic'}
                or row['status'] != gate.decide(row['comparisons'], settings)):
            raise ValueError('Cached gate source/decision mismatch')
    if report['passed'] != all(s['status'] == 'passed' for s in report['sources'].values()):
        raise ValueError('Cached gate aggregate decision mismatch')


def ensure_inputs(plan):
    c = plan['contract']
    if c['source_hashes'] != {p: file_digest(ROOT / p) for p in engine.SOURCES}:
        raise RuntimeError('Fingerprint-protected source files changed during the pilot')
    for item in [c['expert'], c['holdout'], *c['sources'].values()]:
        path = item.get('path', item.get('checkpoint'))
        if file_digest(path) != item['sha256']:
            raise RuntimeError('Protected input changed: ' + path)
    for source in c['sources'].values():
        if file_digest(source['protocol']) != source['protocol_sha256']:
            raise RuntimeError('BC source protocol changed')


def baseline(prepared, source):
    cfg = prepared[0]
    _, actor, reward = engine.load_checkpoint(source['checkpoint'], cfg.device)
    with shared.preserved_rng():
        return dict(source_sha256=source['sha256'], eval_seed=int(cfg.eval.seed),
            episodes=int(cfg.eval.episodes),
            deterministic=engine.evaluate(cfg, actor, reward),
            stochastic=engine.evaluate(cfg, actor, reward, True))


@torch.no_grad()
def diagnostics(prepared, directory, source):
    cfg, _, train, *_ = prepared
    saved = torch.load(directory / 'policy.pt', map_location='cpu', weights_only=True)
    if saved['bc_source_sha256'] != source['sha256']:
        raise ValueError('Final policy BC source mismatch')
    actor = build_actor(saved['actor_architecture'], saved['actor_observation'], saved['actor'], cfg.device).eval()
    _, reference, initial_reward = engine.load_checkpoint(source['checkpoint'], cfg.device)
    obs = train['tensors']['obs']
    kl = torch.cat([gaussian_kl(actor, reference, x).flatten() for x in obs.split(256)])
    summary = read(directory / 'summary.json')
    expected_stage = 'refined_reward' if cfg.rl.refine_reward else 'frozen_reward'
    reward_state, _, _ = engine.load_checkpoint(directory / 'reward.pt', cfg.device)
    if reward_state['training_stage'] != expected_stage or reward_state['bc_source_sha256'] != source['sha256']:
        raise ValueError('Final reward stage/source mismatch')
    if not summary['reference_unchanged']:
        raise RuntimeError('BC reference changed')
    if not cfg.rl.refine_reward and summary['initial_reward_digest'] != summary['final_reward_digest']:
        raise RuntimeError('Frozen reward changed')
    with shared.preserved_rng():
        frozen_scores = {mode: engine.evaluate(cfg, actor, initial_reward, mode == 'stochastic')
                         for mode in ('deterministic', 'stochastic')}
    for mode, score in frozen_scores.items():
        actual = summary['rows'][-1] if mode == 'deterministic' else summary['rows'][-1]['stochastic']
        np.testing.assert_allclose([e['true_return'] for e in score['episodes']],
                                   [e['true_return'] for e in actual['episodes']], rtol=1e-5, atol=1e-3)
    return dict(step=int(saved['step']), source_sha256=source['sha256'],
        expert_state_mean_kl=float(kl.mean()), actor_digest=module_digest(actor),
        frozen_initial_reward_evaluation=frozen_scores, reference_unchanged=True,
        reward_frozen=not cfg.rl.refine_reward,
        initial_reward_digest=summary['initial_reward_digest'], final_reward_digest=summary['final_reward_digest'])


def summarize(output):
    plan = read(output / 'plan.json')
    contract = plan['contract']
    gate_report = read(output / 'gate.json')
    allowed = gate.allowed_cases(gate_report, contract['cases'])
    rows, endpoints = [], []
    for job in contract['jobs']:
        directory = output / job['directory']
        if not (directory / 'summary.json').exists():
            continue
        summary = read(directory / 'summary.json')
        origin = read(output / 'baseline' / f"s{job['seed']}.json")
        diagnostic = read(directory / 'diagnostics.json') if (directory / 'diagnostics.json').exists() else None
        update_metrics = {}
        for line in (directory / 'metrics.jsonl').read_text().splitlines():
            item = json.loads(line)
            if item['stage'] == 'rl':
                update_metrics[item['step']] = item
        for row in summary['rows']:
            for mode in ('deterministic', 'stochastic'):
                evaluation = row if mode == 'deterministic' else row.get('stochastic')
                if evaluation is None and row['step'] == 0:
                    evaluation = origin[mode]
                if evaluation is None:
                    continue
                episodes = evaluation['episodes']
                learning = float(np.mean([e['learning_return'] for e in episodes]))
                initial_learning = None
                if row['step'] == 0:
                    initial_learning = float(np.mean([e['learning_return'] for e in origin[mode]['episodes']]))
                elif diagnostic and diagnostic['step'] == row['step']:
                    initial_learning = float(np.mean([e['learning_return'] for e in
                        diagnostic['frozen_initial_reward_evaluation'][mode]['episodes']]))
                metric = update_metrics.get(row['step'], {})
                item = dict(case=job['case'], seed=job['seed'], step=row['step'], mode=mode,
                    true_return=evaluation['mean_return'], bc_return=origin[mode]['mean_return'],
                    delta_vs_bc=evaluation['mean_return']-origin[mode]['mean_return'],
                    mean_length=evaluation['mean_length'],
                    healthy_full_fraction=float(np.mean([e['length'] == contract['environment_horizon'] and not e['terminated']
                                                        for e in episodes])),
                    current_reward_sum=learning, frozen_initial_reward_sum=initial_learning,
                    sampled_policy_regularizer=metric.get('policy_regularizer'), q_raw=metric.get('q_raw'),
                    reward_loss=metric.get('reward_loss'),
                    expert_state_mean_kl=(diagnostic['expert_state_mean_kl'] if diagnostic and diagnostic['step'] == row['step'] else None))
                rows.append(item)
                if row['step'] == contract['steps']:
                    endpoints.append(item)
    if rows:
        with (output / 'comparison.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    expected = len(contract['seeds']) * len(allowed)
    completed = sum(suite.complete(output / j['directory'], j['signature']) for j in contract['jobs'] if j['case'] in allowed)
    result = dict(mode=contract['mode'], steps=contract['steps'], allowed_cases=allowed,
        blocked_cases=[c for c in contract['cases'] if c not in allowed],
        completed_jobs=completed, expected_allowed_jobs=expected, endpoint_rows=endpoints)
    shared.json_write(output / 'results.json', result)
    lines = ['# 稳定五轨迹 BC → soft RL 配对试验', '',
        f"模式：{contract['mode']}；BC 固定预算 {contract['source_updates']}；RL 固定终点 {contract['steps']} 步。", '',
        f"训练种子：{contract['seeds']}；完成 {completed}/{expected} 个允许任务；拦截：{result['blocked_cases']}。", '',
        f"评估 reset seeds 从 {contract['eval_seed']} 开始，共 {contract['eval_episodes']} 回合／模式。真实奖励只用于评估。", '',
        '| 组别 | 种子 | 模式 | BC 起点 | RL 终点 | 差值 | 平均长度 | 健康跑满率 |',
        '|---|---:|---|---:|---:|---:|---:|---:|']
    for row in endpoints:
        lines.append(f"| {row['case']} | {row['seed']} | {row['mode']} | {row['bc_return']:.2f} | {row['true_return']:.2f} | {row['delta_vs_bc']:+.2f} | {row['mean_length']:.1f} | {row['healthy_full_fraction']:.0%} |")
    lines += ['', '若终点表为空，任务尚未达到声明的固定终点；不得把部分运行作为完整试验。', '',
        'comparison.csv 保存全部评估点。diagnostics.json 额外用初始冻结奖励重评最终策略，并记录专家状态上的解析 KL。',
        '在线修正组的 current_reward_sum 随奖励模型变化，不能直接当成固定标尺；应结合 frozen_initial_reward_sum 和真实回报。',
        '这里只使用少量种子和固定评估状态，属于探索性证据；通过门控与短跑稳定均不证明收敛。',
        '恢复会保留 replay、优化器及 RNG，但会重新 reset 模拟器，不承诺与不断训逐位一致。', '']
    (output / 'report.zh-CN.md').write_text('\n'.join(lines), encoding='utf-8')
    return result


def run(args):
    validate(args)
    if args.phase == 'report':
        return summarize(args.output)
    plan, jobs, settings = preflight(args)
    # Environment horizon is fixed by each source checkpoint, including test fixtures.
    horizons = {int(job['prepared'][0].env.max_episode_steps) for job in jobs}
    if len(horizons) != 1:
        raise ValueError('Source environment horizons differ')
    plan['contract']['environment_horizon'] = horizons.pop()
    plan['signature'] = digest(plan['contract'])
    if args.phase == 'check':
        report = run_gate(plan, args, settings)
        validate_gate(report, plan, settings)
        ensure_inputs(plan)
        return dict(preflight='passed', files_written=False, mode=plan['contract']['mode'],
            gate_passed=report['passed'], gate_statuses={s:r['status'] for s,r in report['sources'].items()},
            allowed_cases=gate.allowed_cases(report, args.cases),
            blocked_cases=[c for c in args.cases if c not in gate.allowed_cases(report, args.cases)], output=str(args.output),
            jobs=len(jobs), steps=args.steps, source_updates=args.source_updates,
            devices=sorted({job['prepared'][0].device for job in jobs}))
    root_plan = args.output / 'plan.json'
    if root_plan.exists():
        if read(root_plan)['signature'] != plan['signature']:
            raise ValueError('Pilot source/config/runtime/code changed; use a new output directory')
    elif args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Nonempty output without a matching pilot plan')
    args.output.mkdir(parents=True, exist_ok=True)
    shared.json_write(root_plan, plan)
    gate_path = args.output / 'gate.json'
    if gate_path.exists():
        report = read(gate_path)
    else:
        report = run_gate(plan, args, settings)
        shared.json_write(gate_path, report)
    validate_gate(report, plan, settings)
    allowed = gate.allowed_cases(report, args.cases)
    status = dict(signature=plan['signature'], mode=plan['contract']['mode'], status='running',
                  allowed_cases=allowed, started_unix=time.time())
    shared.json_write(args.output / 'status.json', status)
    try:
        baseline_dir = args.output / 'baseline'
        baseline_dir.mkdir(exist_ok=True)
        for seed in args.seeds:
            target = baseline_dir / f's{seed}.json'
            source = plan['contract']['sources'][str(seed)]
            if target.exists():
                saved = read(target)
                if saved['source_sha256'] != source['sha256'] or saved['eval_seed'] != args.eval_seed or saved['episodes'] != args.eval_episodes:
                    raise ValueError('Baseline configuration/source mismatch')
            else:
                prepared = next(j['prepared'] for j in jobs if j['seed'] == seed)
                shared.json_write(target, baseline(prepared, source))
        for job in jobs:
            if job['case'] not in allowed:
                continue
            directory = args.output / job['directory']
            source = plan['contract']['sources'][str(job['seed'])]
            if suite.complete(directory, job['signature']):
                continue
            shared.event(args.output, 'job_start', case=job['case'], seed=job['seed'], source=source['sha256'])
            rows = engine.train_rl(job['prepared'], source['checkpoint'], directory,
                resume=(directory / 'last.pt').exists(), stop_after=args.stop_after)
            shared.json_write(directory / 'diagnostics.json', diagnostics(job['prepared'], directory, source))
            if rows[-1]['step'] == args.steps:
                suite.mark_complete(directory, job['signature'])
            summarize(args.output)
            shared.event(args.output, 'job_finished', case=job['case'], seed=job['seed'], step=rows[-1]['step'])
        ensure_inputs(plan)
        result = summarize(args.output)
        status.update(status=('complete' if result['completed_jobs'] == result['expected_allowed_jobs'] else 'partial'),
            finished_unix=time.time(), protected_inputs_unchanged=True,
            completed_jobs=result['completed_jobs'], expected_allowed_jobs=result['expected_allowed_jobs'],
            blocked_cases=result['blocked_cases'])
        shared.json_write(args.output / 'status.json', status)
        return result
    except Exception as error:
        status.update(status='failed', error=str(error), finished_unix=time.time())
        shared.json_write(args.output / 'status.json', status)
        raise


def main(argv=None):
    args = parser().parse_args(argv)
    result = run(args)
    print(json.dumps(result, indent=2), flush=True)
    blocked = result.get('blocked_cases')
    return 3 if blocked else 0


if __name__ == '__main__':
    raise SystemExit(main())
