"""Staged, resumable CSIL component ablations; no automatic reward-based selection."""
import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omegaconf import OmegaConf
from dataset.bc_dataset import file_digest
from scripts import csil_experiment as engine


BC_CONDITIONS = {
    'D0': {'csil.architecture': 'native', 'csil.fixed_std': .1, 'bc.objective': 'current', 'bc.entropy_floor': None},
    'D1': {'csil.architecture': 'native', 'csil.fixed_std': .1, 'bc.objective': 'action_mse', 'bc.entropy_floor': None},
    'D2': {'csil.architecture': 'native', 'csil.fixed_std': None, 'bc.objective': 'faithful', 'bc.entropy_floor': None},
    'D3': {'csil.architecture': 'hetstat', 'csil.fixed_std': None, 'csil.activation': 'linear', 'bc.objective': 'faithful'},
    'D4': {'csil.architecture': 'hetstat', 'csil.fixed_std': None, 'csil.activation': 'triangle', 'bc.objective': 'faithful'},
    'D5': {'csil.architecture': 'hetstat', 'csil.fixed_std': None, 'csil.activation': 'triangle', 'bc.objective': 'faithful', 'bc.entropy_floor': None},
    'D6': {'csil.architecture': 'native', 'csil.fixed_std': None, 'bc.objective': 'calibrate', 'bc.entropy_floor': None},
}
RL_CONDITIONS = {
    'R0': {},
    'R1_no_init': {'rl.warm_start': False},
    'R2_entropy': {'rl.regularizer': 'entropy'},
    'R3_no_demo': {'rl.demo_fraction': 0.},
    'R4_demo20': {'rl.demo_fraction': .2},
    'R5_no_qpre': {'rl.critic_pretrain': 0},
    'R6_no_qreg': {'rl.critic_grad_penalty': 0.},
    'R7_online_reward': {'rl.refine_reward': True},
    'R8_no_prior': {'reward.prior': 'none', 'rl.reward_prior_override': 'none'},
    'R9_beta1': {'rl.beta_ratio': 1.},
    'R10_single_q': {'rl.double_q': False},
    'R11_no_qnorm': {'rl.critic_layer_norm': False},
}
DEFAULT_RL = list(RL_CONDITIONS)[:9]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase', choices=['bc', 'rl', 'eval', 'all'], default='bc')
    p.add_argument('--expert', type=Path, default=ROOT / 'experts/bc_demo_count_20261028/Hopper-v5_train5.npz')
    p.add_argument('--holdout', type=Path, default=ROOT / 'experts/bc_demo_count_20261028/Hopper-v5_holdout10.npz')
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--demo-counts', nargs='+', type=int, default=[1, 5])
    p.add_argument('--bc-conditions', nargs='+', choices=list(BC_CONDITIONS), default=list(BC_CONDITIONS))
    p.add_argument('--rl-conditions', nargs='+', choices=list(RL_CONDITIONS), default=DEFAULT_RL)
    p.add_argument('--rl-source', choices=list(BC_CONDITIONS), default='D4')
    p.add_argument('--eval-updates', nargs='+', type=int, default=[400, 4000])
    p.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='auto')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--set', action='append', default=[], dest='overrides')
    p.add_argument('--stop-after-bc', type=int)
    p.add_argument('--stop-after-rl', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--allow-smoke', action='store_true')
    p.add_argument('--preference-root', type=Path, default=ROOT / 'datasets/preference_transformer/hopper-medium-replay-v2')
    p.add_argument('--d4rl', type=Path, default=ROOT / 'datasets/d4rl/hopper-medium-replay-v2.hdf5')
    p.add_argument('--minari-cache', type=Path, default=ROOT / 'experts/minari_cache')
    p.add_argument('--bootstrap', type=int, default=1000)
    return p


def job_path(root, phase, demos, condition, seed):
    return Path(root) / phase / f'd{demos}' / condition / f's{seed}'


def make_config(base, args, demos, seed, phase, condition):
    cfg = deepcopy(base)
    cfg.seed, cfg.expert.demos = seed, demos
    table = BC_CONDITIONS if phase == 'bc' else RL_CONDITIONS
    # RL always uses one declared BC source, held fixed across its ablations.
    if phase == 'rl':
        for name, value in BC_CONDITIONS[args.rl_source].items():
            OmegaConf.update(cfg, name, value, merge=False)
    for name, value in table[condition].items():
        OmegaConf.update(cfg, name, value, merge=False)
    if (phase == 'bc' and condition == 'D6') or (phase == 'rl' and args.rl_source == 'D6'):
        cfg.bc.calibrate_from = str(job_path(args.output, 'bc', demos, 'D0', seed) / f'bc_u{cfg.rl.checkpoint_update}.pt')
    cfg.output_dir = str(job_path(args.output, phase, demos, condition, seed).resolve())
    return cfg


def completed(directory, signature):
    receipt = Path(directory) / 'complete.json'
    if not receipt.is_file():
        return False
    value = json.loads(receipt.read_text(encoding='utf-8'))
    if value['signature'] != signature:
        raise ValueError('Completed job protocol changed')
    for relative, sha in value['files'].items():
        path = Path(directory) / relative
        if not path.is_file() or file_digest(path) != sha:
            raise ValueError('Completed job output changed or missing: ' + str(path))
    return True


def mark_completed(directory, signature):
    directory = Path(directory)
    files = {str(path.relative_to(directory)): file_digest(path) for path in directory.rglob('*')
             if path.is_file() and path.name not in ('complete.json', 'metrics.jsonl') and not path.name.endswith('.tmp')}
    engine.json_write(directory / 'complete.json', dict(signature=signature, files=files))


def summarize(root):
    rows = []
    for path in sorted(Path(root).glob('bc/d*/D*/s*/summary.json')):
        phase, demos, condition, seed = path.relative_to(root).parts[:4]
        for row in json.loads(path.read_text(encoding='utf-8'))['rows']:
            rows.append(dict(phase=phase, demos=int(demos[1:]), condition=condition, seed=int(seed[1:]),
                budget=row['budget'], actual_updates=row['updates'], stopped=row['stopped'],
                mean_return=row['deterministic']['mean_return'], stochastic_return=row['stochastic']['mean_return'],
                mean_length=row['deterministic']['mean_length'], train_rmse=row['train']['rmse'],
                holdout_rmse=row['holdout']['rmse'] if row['holdout'] else None,
                entropy=row['train']['entropy'], parameters=row['parameters']))
    for path in sorted(Path(root).glob('rl/d*/R*/s*/summary.json')):
        phase, demos, condition, seed = path.relative_to(root).parts[:4]
        info = json.loads(path.read_text(encoding='utf-8'))
        for row in info['rows']:
            rows.append(dict(phase=phase, demos=int(demos[1:]), condition=condition, seed=int(seed[1:]),
                budget=row['step'], mean_return=row['mean_return'], mean_length=row['mean_length'],
                stochastic_return=row.get('stochastic', {}).get('mean_return'),
                fixed_reward=info['fixed_reward'], reference_unchanged=info['reference_unchanged']))
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (Path(root) / 'comparison.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return rows


def evaluate_rewards(args):
    from scripts import evaluate_bc_reward_generalization as evaluation
    argv = ['--output', str(args.output / 'reward_evaluation'), '--device', args.device,
            '--threads', str(args.threads), '--bootstrap', str(args.bootstrap),
            '--expert', str(args.expert), '--exclude-npz', str(args.holdout),
            '--minari-plan', str(ROOT / 'conf/eval/bc_reward_hopper_dev_20261101.json'),
            '--d4rl', str(args.d4rl), '--preference-replay', str(args.d4rl)]
    for group in ('expert', 'medium'):
        argv.extend(['--minari', f'{group}={args.minari_cache}/mujoco/hopper/{group}-v0/data/main_data.hdf5'])
    for kind in ('script', 'human'):
        for split in ('train', 'eval'):
            argv.extend([f'--{kind}-preferences', str(args.preference_root / f'num500_{kind}_{split}.npz')])
    selected = []
    for demos in args.demo_counts:
        for condition in args.bc_conditions:
            for seed in args.seeds:
                for update in args.eval_updates:
                    path = job_path(args.output, 'bc', demos, condition, seed) / f'bc_u{update}.pt'
                    if not path.is_file():
                        raise FileNotFoundError('Missing requested reward checkpoint: ' + str(path))
                    label = f'{condition}_d{demos}_s{seed}_u{update}'
                    argv.extend(['--checkpoint', f'{label}={path}'])
                    selected.append(label)
    argv.extend(['--primary', selected[0]])
    if args.resume and (args.output / 'reward_evaluation/protocol.json').is_file():
        argv.append('--resume')
    if args.check_only:
        argv.append('--check-only')
    return evaluation.run(evaluation.parser().parse_args(argv))


def run(args):
    for values, name in [(args.seeds, 'seeds'), (args.demo_counts, 'demo-counts'),
                         (args.bc_conditions, 'bc-conditions'), (args.rl_conditions, 'rl-conditions')]:
        if not values or len(set(values)) != len(values):
            raise ValueError(name + ' must be nonempty and unique')
    if args.threads < 1 or min(args.demo_counts) < 1 or any(s < 0 or s >= 2**32 for s in args.seeds):
        raise ValueError('Invalid seeds, demo counts or threads')
    base = engine.configuration(args.overrides)
    base.expert.path, base.holdout = str(args.expert.resolve()), str(args.holdout.resolve())
    base.expert.allow_smoke = args.allow_smoke
    base.device, base.torch_threads = args.device, args.threads
    base.output_dir = str(args.output.resolve())
    # Validate the actual data and each architecture before creating any directory.
    first = deepcopy(base)
    first.expert.demos = max(args.demo_counts)
    prepared = engine.prepare(first)
    base.device = prepared[0].device
    for condition in args.bc_conditions:
        cfg = make_config(base, args, args.demo_counts[0], args.seeds[0], 'bc', condition)
        if condition == 'D6' and not Path(cfg.bc.calibrate_from).is_file():
            cfg.bc.objective, cfg.bc.calibrate_from = 'faithful', None
        engine.prepare(cfg)
    for condition in args.rl_conditions:
        engine.validate_config(make_config(base, args, args.demo_counts[0], args.seeds[0], 'rl', condition))
    budgets = set(map(int, base.bc.snapshots)) | {int(base.bc.updates)}
    if args.stop_after_bc is not None and args.stop_after_bc not in budgets:
        raise ValueError('--stop-after-bc must be a snapshot')
    if 'D6' in args.bc_conditions and int(base.rl.checkpoint_update) not in budgets:
        raise ValueError('D6 requires a D0 snapshot at rl.checkpoint_update')
    if args.stop_after_bc is not None and args.stop_after_bc < base.rl.checkpoint_update and (
            'D6' in args.bc_conditions or args.phase == 'all'):
        raise ValueError('BC stopping budget precedes a required calibration/RL snapshot')
    protocol = dict(format='copt-csil-ablation-v1', base=prepared[-1]['protocol'], seeds=args.seeds,
        demo_counts=args.demo_counts, bc_matrix=BC_CONDITIONS, rl_matrix=RL_CONDITIONS,
        rl_source=args.rl_source, checkpoint_selection='fixed budget; no selection on true returns or preference labels')
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if args.phase == 'eval' and args.check_only:
        return evaluate_rewards(args)
    if args.check_only:
        # BC dependencies not created yet are explicitly declared rather than loaded.
        if args.phase in ('rl', 'all') and args.phase == 'rl':
            for demos in args.demo_counts:
                for seed in args.seeds:
                    checkpoint = job_path(args.output, 'bc', demos, args.rl_source, seed) / f'bc_u{base.rl.checkpoint_update}.pt'
                    engine.load_checkpoint(checkpoint, base.device)
        print(json.dumps(dict(preflight='passed', upstream=engine.UPSTREAM, seeds=args.seeds,
            demo_counts=args.demo_counts, bc_conditions=args.bc_conditions, rl_conditions=args.rl_conditions,
            planned_dependency='D6 uses D0 at the declared BC budget', files_written=False), indent=2), flush=True)
        return dict(protocol=protocol, signature=signature)
    root_plan = args.output / 'plan.json'
    if root_plan.exists():
        if not args.resume:
            raise FileExistsError('Suite output exists; use --resume')
        if json.loads(root_plan.read_text(encoding='utf-8'))['signature'] != signature:
            raise ValueError('Suite data/source/config/runtime changed; use a new output directory')
    elif args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Output is nonempty without a matching plan.json')
    args.output.mkdir(parents=True, exist_ok=True)
    engine.json_write(root_plan, dict(protocol=protocol, signature=signature))
    engine.event(args.output, 'invocation', phase=args.phase, bc_conditions=args.bc_conditions,
        rl_conditions=args.rl_conditions, stop_after_bc=args.stop_after_bc, stop_after_rl=args.stop_after_rl)
    if args.phase in ('bc', 'all'):
        conditions = list(args.bc_conditions)
        if 'D6' in conditions:
            conditions = ['D0'] + [c for c in conditions if c != 'D0']
        for demos in args.demo_counts:
            for seed in args.seeds:
                for condition in conditions:
                    cfg = make_config(base, args, demos, seed, 'bc', condition)
                    directory = job_path(args.output, 'bc', demos, condition, seed)
                    job = engine.prepare(cfg)
                    if completed(directory, job[-1]['signature']):
                        print(f'Skipping completed BC d{demos}/{condition}/s{seed}', flush=True)
                        continue
                    engine.train_bc(job, directory, args.resume, args.stop_after_bc)
                    if args.stop_after_bc is None or args.stop_after_bc == cfg.bc.updates:
                        mark_completed(directory, job[-1]['signature'])
                    summarize(args.output)
    if args.phase in ('rl', 'all'):
        for demos in args.demo_counts:
            for seed in args.seeds:
                checkpoint = job_path(args.output, 'bc', demos, args.rl_source, seed) / f'bc_u{base.rl.checkpoint_update}.pt'
                for condition in args.rl_conditions:
                    cfg = make_config(base, args, demos, seed, 'rl', condition)
                    job = engine.prepare(cfg)
                    directory = job_path(args.output, 'rl', demos, condition, seed)
                    job_signature = hashlib.sha256((job[-1]['signature'] + file_digest(checkpoint)).encode()).hexdigest()
                    if completed(directory, job_signature):
                        print(f'Skipping completed RL d{demos}/{condition}/s{seed}', flush=True)
                        continue
                    engine.train_rl(job, checkpoint, directory, args.resume, args.stop_after_rl)
                    if args.stop_after_rl is None or args.stop_after_rl == cfg.rl.steps:
                        mark_completed(directory, job_signature)
                    summarize(args.output)
    if args.phase == 'eval':
        return evaluate_rewards(args)
    return summarize(args.output)


if __name__ == '__main__':
    run(parser().parse_args())
