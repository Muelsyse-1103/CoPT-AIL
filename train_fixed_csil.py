"""CLI for CSIL components on the native CoPT data/critic framework."""
import argparse
from pathlib import Path

from scripts import csil_experiment as engine


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stage', choices=['bc', 'rl', 'all'], default='all')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--set', action='append', default=[], dest='overrides')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after', type=int, help='BC snapshot budget, or RL environment steps')
    return p


def run(args):
    if args.stage == 'all' and args.stop_after is not None:
        raise ValueError('--stop-after requires --stage bc or --stage rl; use the batch runner for two separate limits')
    cfg = engine.configuration(args.overrides)
    cfg.output_dir = str(args.output.resolve())
    prepared = engine.prepare(cfg)
    if args.stage == 'rl' and args.checkpoint is None:
        raise ValueError('--stage rl requires --checkpoint')
    if args.output.exists() and not args.resume and not args.check_only:
        raise FileExistsError('Output already exists; use --resume or a new directory')
    if args.check_only:
        if args.checkpoint:
            engine.load_checkpoint(args.checkpoint, cfg.device)
        print('CSIL preflight passed; no files written.', flush=True)
        return prepared[-1]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ('bc', 'all'):
        engine.train_bc(prepared, args.output / 'bc', args.resume, args.stop_after if args.stage == 'bc' else None)
    if args.stage in ('rl', 'all'):
        checkpoint = args.checkpoint or args.output / 'bc' / f'bc_u{cfg.rl.checkpoint_update}.pt'
        engine.train_rl(prepared, checkpoint, args.output / 'rl', args.resume,
                        args.stop_after if args.stage == 'rl' else None)


if __name__ == '__main__':
    run(parser().parse_args())
