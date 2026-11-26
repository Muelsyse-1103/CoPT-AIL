"""Controlled study: BC protocol ladder, then matched frozen/refined RL arms."""
import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf
from csil_reference import experiment as engine
from scripts import csil_experiment as shared
from dataset.bc_dataset import file_digest

BC_CASES = {
    'C0': {'bc.learning_rate': .0003, 'bc.sampler': 'shuffle', 'reference.density_mode': 'exact_tanh'},
    'C1': {'bc.learning_rate': .001, 'bc.sampler': 'shuffle', 'reference.density_mode': 'exact_tanh'},
    'C2': {'bc.learning_rate': .001, 'bc.sampler': 'replacement', 'reference.density_mode': 'exact_tanh'},
    'C3': {'bc.learning_rate': .001, 'bc.sampler': 'replacement', 'reference.density_mode': 'acme_tail'},
}
RL_CASES = {
    'fixed_copt': {'reference.critic_kind': 'copt', 'reference.kl_estimator': 'analytic',
        'reference.target_value_bound': False, 'reference.reset_critic_optimizer': False,
        'reference.critic_pretrain_lr': .0003, 'rl.double_q': True, 'rl.critic_layer_norm': True,
        'rl.batch_size': 256, 'rl.refine_reward': False},
    'fixed_aligned': {'rl.refine_reward': False},
    'refine_aligned': {'rl.refine_reward': True},
}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase', choices=['bc', 'rl', 'all'], default='bc')
    p.add_argument('--expert', type=Path, default=engine.ROOT / 'experts/bc_demo_count_20261028/Hopper-v5_train5.npz')
    p.add_argument('--holdout', type=Path, default=engine.ROOT / 'experts/bc_demo_count_20261028/Hopper-v5_holdout10.npz')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--demo-counts', type=int, nargs='+', default=[1, 5])
    p.add_argument('--bc-cases', choices=list(BC_CASES), nargs='+', default=list(BC_CASES))
    p.add_argument('--rl-cases', choices=list(RL_CASES), nargs='+', default=list(RL_CASES))
    p.add_argument('--rl-source', choices=list(BC_CASES), default='C3')
    p.add_argument('--set', action='append', default=[], dest='overrides')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--stop-after-bc', type=int)
    p.add_argument('--stop-after-rl', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--allow-smoke', action='store_true')
    return p


def path(root, phase, demos, case, seed):
    return Path(root) / phase / f'd{demos}' / case / f's{seed}'


def job_config(base, args, demos, seed, phase, case):
    cfg = deepcopy(base)
    cfg.seed, cfg.expert.demos = seed, demos
    for name, value in BC_CASES[case if phase == 'bc' else args.rl_source].items():
        OmegaConf.update(cfg, name, value, merge=False)
    if phase == 'rl':
        for name, value in RL_CASES[case].items():
            OmegaConf.update(cfg, name, value, merge=False)
    cfg.reference.rl_source = args.rl_source
    cfg.output_dir = str(path(args.output, phase, demos, case, seed).resolve())
    return cfg


def complete(directory, signature):
    receipt = Path(directory) / 'complete.json'
    if not receipt.exists():
        return False
    state = json.loads(receipt.read_text())
    if state.get('family') != engine.FAMILY or state['signature'] != signature:
        raise ValueError('Reference completed-job protocol mismatch')
    for name, digest in state['files'].items():
        if not (Path(directory) / name).is_file() or file_digest(Path(directory) / name) != digest:
            raise ValueError('Reference completed output changed: ' + name)
    return True


def mark_complete(directory, signature):
    directory = Path(directory)
    files = {str(p.relative_to(directory)): file_digest(p) for p in directory.rglob('*')
             if p.is_file() and p.name not in ('metrics.jsonl', 'complete.json') and not p.name.endswith('.tmp')}
    shared.json_write(directory / 'complete.json', dict(family=engine.FAMILY, signature=signature, files=files))


def summarize(root):
    rows = []
    for p in sorted(Path(root).glob('bc/d*/C*/s*/summary.json')):
        _, demo, case, seed, _ = p.relative_to(root).parts
        for r in json.loads(p.read_text())['rows']:
            rows.append(dict(phase='bc', demos=int(demo[1:]), case=case, seed=int(seed[1:]),
                budget=r['budget'], actual_updates=r['updates'], mean_return=r['deterministic']['mean_return'],
                stochastic_return=r['stochastic']['mean_return'], early30=r['deterministic']['early30_fraction'],
                train_rmse=r['train']['rmse'], holdout_rmse=r['holdout']['rmse'] if r['holdout'] else None,
                holdout_nll=r['holdout']['nll'] if r['holdout'] else None, actor_digest=r['actor_digest']))
    for p in sorted(Path(root).glob('rl/d*/*/s*/summary.json')):
        _, demo, case, seed, _ = p.relative_to(root).parts
        info = json.loads(p.read_text())
        for r in info['rows']:
            rows.append(dict(phase='rl', demos=int(demo[1:]), case=case, seed=int(seed[1:]), budget=r['step'],
                mean_return=r['mean_return'], stochastic_return=r.get('stochastic', {}).get('mean_return'),
                early30=r['early30_fraction'], fixed_reward=info['fixed_reward'],
                reference_unchanged=info['reference_unchanged'], bc_source_sha256=info['bc_source_sha256']))
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (Path(root) / 'comparison.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return rows


def run(args):
    for name in ('seeds', 'demo_counts', 'bc_cases', 'rl_cases'):
        values = getattr(args, name)
        if not values or len(set(values)) != len(values):
            raise ValueError('Cases, seeds and demo counts must be unique and nonempty')
    if args.threads < 1 or min(args.demo_counts) < 1:
        raise ValueError('Invalid threads or demo counts')
    base = engine.configuration(args.overrides)
    base.expert.path, base.holdout = str(args.expert.resolve()), str(args.holdout.resolve())
    base.device, base.torch_threads, base.expert.allow_smoke = args.device, args.threads, args.allow_smoke
    base.output_dir = str(args.output.resolve())
    first = deepcopy(base); first.expert.demos = max(args.demo_counts)
    prepared = engine.prepare(first)
    base.device = prepared[0].device
    # Validate every selected condition before creating any output directory.
    for case in args.bc_cases:
        engine.prepare(job_config(base, args, args.demo_counts[0], args.seeds[0], 'bc', case))
    for case in args.rl_cases:
        engine.prepare(job_config(base, args, args.demo_counts[0], args.seeds[0], 'rl', case))
    budgets = set(base.bc.snapshots) | {base.bc.updates}
    if args.stop_after_bc is not None and args.stop_after_bc not in budgets:
        raise ValueError('BC stopping budget must name a snapshot')
    if args.stop_after_rl is not None and not 0 <= args.stop_after_rl <= base.rl.steps:
        raise ValueError('RL stopping budget outside total budget')
    if args.phase == 'all' and (args.rl_source not in args.bc_cases or (
            args.stop_after_bc is not None and args.stop_after_bc < base.rl.checkpoint_update)):
        raise ValueError('All requires the declared BC source case and its full source budget')
    if args.phase == 'rl':
        for demos in args.demo_counts:
            for seed in args.seeds:
                checkpoint = path(args.output, 'bc', demos, args.rl_source, seed) / f'bc_u{base.rl.checkpoint_update}.pt'
                state, _, _ = engine.load_checkpoint(checkpoint, base.device)
                if state['pretraining']['updates'] != base.rl.checkpoint_update or state['training_stage'] != 'bc':
                    raise ValueError('RL source is not the declared BC training snapshot')
    protocol = dict(family=engine.FAMILY, base=prepared[-1]['protocol'], seeds=args.seeds, demo_counts=args.demo_counts,
        bc_cases=BC_CASES, rl_cases=RL_CASES, source_case=args.rl_source, source_updates=int(base.rl.checkpoint_update),
        selection='fixed budget; holdout/environment rewards never select checkpoints',
        intentional_migration='CoPT/PyTorch, Hopper-v5/Minari, standardized inputs; not an exact original-data reproduction')
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    plan = dict(protocol=protocol, signature=signature)
    if args.check_only:
        print(json.dumps(dict(preflight='passed', files_written=False, family=engine.FAMILY,
            bc_cases=args.bc_cases, rl_cases=args.rl_cases, bc_learning_rates=[BC_CASES[c]['bc.learning_rate'] for c in args.bc_cases],
            rl_source=f'{args.rl_source}/bc_u{base.rl.checkpoint_update}.pt', jax_parity='separate optional dependency gate')), flush=True)
        return plan
    root_plan = args.output / 'plan.json'
    if root_plan.exists():
        old = json.loads(root_plan.read_text())
        if old.get('protocol', {}).get('family') != engine.FAMILY:
            raise ValueError('Output belongs to a different experiment family')
        if not args.resume or old['signature'] != signature:
            raise ValueError('Reference study exists or source/config/data changed; use matching resume or a new directory')
    elif args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Nonempty output without a reference plan')
    args.output.mkdir(parents=True, exist_ok=True)
    shared.json_write(root_plan, plan)
    shared.event(args.output, 'invocation', phase=args.phase, bc_cases=args.bc_cases, rl_cases=args.rl_cases,
                 stop_after_bc=args.stop_after_bc, stop_after_rl=args.stop_after_rl)
    if args.phase in ('bc', 'all'):
        for demos in args.demo_counts:
            for seed in args.seeds:
                for case in args.bc_cases:
                    job = engine.prepare(job_config(base, args, demos, seed, 'bc', case))
                    directory = path(args.output, 'bc', demos, case, seed)
                    if complete(directory, job[-1]['signature']):
                        continue
                    engine.train_bc(job, directory, args.resume, args.stop_after_bc)
                    if args.stop_after_bc is None or args.stop_after_bc == base.bc.updates:
                        mark_complete(directory, job[-1]['signature'])
                    summarize(args.output)
    if args.phase in ('rl', 'all'):
        for demos in args.demo_counts:
            for seed in args.seeds:
                checkpoint = path(args.output, 'bc', demos, args.rl_source, seed) / f'bc_u{base.rl.checkpoint_update}.pt'
                for case in args.rl_cases:
                    job = engine.prepare(job_config(base, args, demos, seed, 'rl', case))
                    directory = path(args.output, 'rl', demos, case, seed)
                    job_signature = hashlib.sha256((job[-1]['signature'] + file_digest(checkpoint)).encode()).hexdigest()
                    if complete(directory, job_signature):
                        continue
                    engine.train_rl(job, checkpoint, directory, args.resume, args.stop_after_rl)
                    if args.stop_after_rl is None or args.stop_after_rl == base.rl.steps:
                        mark_complete(directory, job_signature)
                    summarize(args.output)
    return summarize(args.output)
