"""Reference RL phase behind the reward ranking gate (csil_reference/reward_gate.py).

The gate scores every declared BC source first and writes OUTPUT/gate/reward_gate.json. Frozen-reward
arms run only when every source passes; the refined arm always runs, because correcting a mis-ranked
reward online is its purpose. Exit code 0: every requested arm ran. Exit code 3: at least one requested
arm was blocked (allowed arms, if any, still ran). Study signatures are unchanged by this wrapper.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csil_reference import experiment as engine  # noqa: E402
from csil_reference.reward_gate import GateSettings, allowed_cases, run_gate  # noqa: E402
from csil_reference.suite import parser as suite_parser, run  # noqa: E402

BLOCKED = 3


def parser():
    p = suite_parser()
    p.description = __doc__
    p.set_defaults(phase='rl')
    defaults = GateSettings()
    p.add_argument('--gate-episodes', type=int, default=defaults.episodes)
    p.add_argument('--gate-seed', type=int, default=defaults.seed)
    p.add_argument('--gate-min-agreement', type=float, default=defaults.min_agreement)
    p.add_argument('--gate-min-pairs', type=int, default=defaults.min_pairs)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.phase != 'rl' or args.check_only:
        p.error('the gated entrypoint only runs --phase rl; use run_csil_reference.sh check for preflight')
    settings = GateSettings(args.gate_episodes, args.gate_seed, args.gate_min_agreement, args.gate_min_pairs)
    update = int(engine.configuration(args.overrides).rl.checkpoint_update)
    report = run_gate(args.output, args.demo_counts, args.seeds, args.rl_source, update, args.holdout,
                      settings, args.allow_smoke)
    allowed = allowed_cases(report, args.rl_cases)
    blocked = [case for case in args.rl_cases if case not in allowed]
    print(json.dumps(dict(stage='reward_gate', passed=report['passed'], statuses=report['statuses'],
                          running=allowed, blocked=blocked,
                          report=str(Path(args.output) / 'gate' / 'reward_gate.json'))), flush=True)
    if allowed:
        args.rl_cases = allowed
        run(args)
    return BLOCKED if blocked else 0


if __name__ == '__main__':
    raise SystemExit(main())
