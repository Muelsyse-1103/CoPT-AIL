"""Branch the verified BC4000 Hopper runs at 30k and vary only the terminal target."""

import argparse
import importlib
import math
from pathlib import Path
import sys

import numpy as np
import torch

from agent.coherent import Replay, mixed_batch
from csil_reference.experiment import learner_config
from reward_benchmark.common import code_hashes, digest, input_record, read_json, verify_inputs, write_json
from scripts import csil_experiment as shared
from scripts.audit_bc_action_branches import restore, snapshot
from scripts.run_csil_absorbing_ablation import AbsorbingLearner
from wrappers.fixed_bc_wrapper import make_bc_env, module_digest


ARMS = {'zero': 0., 'absorbing': -1.}
MODES = ('deterministic', 'stochastic')


def load_parent(source, seed):
    published = read_json(source / 'plan.json')
    if digest({k: v for k, v in published.items() if k != 'signature'}) != published['signature']:
        raise ValueError('Historical plan signature mismatch')
    if (published['episode'] != 987 or published['start'] != 30000 or published['smoke']
            or published['target'] != 50000 or published['interval'] != 5000
            or published['confirm_count'] != 12 or code_hashes() != published['code_hashes']):
        raise ValueError('Expected the unchanged 30k-to-50k single-demo plan')
    records = published['jobs']['bc4000'][str(seed)]
    verify_inputs(records.values())
    parent = read_json(records['protocol.json']['path'])
    origin = read_json(records['summary.json']['path'])
    if origin['step'] != published['start'] or origin['signature'] != parent['signature']:
        raise ValueError('Expected a complete 30k origin')
    base = source.parent
    sys.path.insert(0, str(base))
    try:
        old = importlib.import_module('run_bc_reward_rl_ablation')
        rollout = importlib.import_module('run_single_demo_bc_ablation').rollout
    finally:
        sys.path.remove(str(base))
    cfg, receipt, expert, roles, prepared = old.prepare(Path(published['source']), 'baseline', seed, False)
    if digest(prepared) != digest(parent) or any(item != parent['roles']['reward'] for item in parent['roles'].values()):
        raise ValueError('Parent training protocol or BC4000 roles differ')
    verify_inputs(receipt['inputs'])
    if (expert['provenance']['episode_ids'] != [987] or len(expert['dataset']) != 1000
            or cfg.rl.refine_reward or cfg.rl.updates_per_step != 1 or cfg.device != 'cpu'):
        raise ValueError('Expected a frozen CPU run with episode 987 only')
    return published, records, parent, origin, cfg, receipt['spec'], expert, roles, rollout


def check_terminal_targets(learner, expert):
    first = {k: expert[k][:4] for k in ('obs', 'actions', 'next_obs')}
    terminated = torch.tensor([[0.], [1.], [0.], [1.]])
    batch = dict(**first, terminated=terminated, truncated=torch.tensor([[0.], [0.], [1.], [1.]]))
    continuation = learner.absorbing_value
    with shared.preserved_rng():
        observed = learner.target_values(batch)
    try:
        learner.absorbing_value = 0.
        with shared.preserved_rng():
            original = learner.target_values(batch)
    finally:
        learner.absorbing_value = continuation
    delta = observed - original
    expected = learner.cfg['gamma'] * continuation * terminated
    torch.testing.assert_close(delta, expected, rtol=0, atol=1e-5)
    return delta.flatten().tolist()


def train(args):
    torch.set_num_threads(1)
    plan, records, parent, origin, cfg, spec, expert, roles, rollout = load_parent(args.source, args.seed)
    start, target = plan['start'], plan['target']
    interval = plan['interval']
    if args.smoke:
        target, interval = start + 10, 5
    limit = target if args.stop_after is None else args.stop_after
    if not start < limit <= target or (limit - start) % interval:
        raise ValueError('Stop on a declared evaluation step')
    confirm_count = 2 if args.smoke else plan['confirm_count']
    protocol = dict(origin=records, historical_plan=plan['signature'], historical_protocol=parent['signature'],
        script=input_record(__file__), backing_data=expert['provenance'], spec=spec, roles=parent['roles'],
        update_start=origin['updates'], start=start, target=target, interval=interval, arm=args.arm, seed=args.seed,
        first_reset=args.seed + 300000 + start, eval_seed=plan['confirm_seed'], eval_count=confirm_count,
        gamma=float(cfg.gamma), absorbing_reward=ARMS[args.arm], smoke=args.smoke)
    signature = digest(protocol)
    directory = args.output / 'jobs' / args.arm / f's{args.seed}'
    directory.mkdir(parents=True, exist_ok=True)
    last = directory / 'last.pt'
    if any(directory.iterdir()) and not args.resume:
        raise FileExistsError(f'An existing job must use --resume: {directory}')
    protocol_path = directory / 'protocol.json'
    if protocol_path.exists() and read_json(protocol_path) != dict(signature=signature, **protocol):
        raise ValueError('Resume contract changed')
    if last.exists():
        source = last
        expected_signature = signature
    else:
        source = Path(records['last.pt']['path'])
        expected_signature = parent['signature']
    saved = torch.load(source, weights_only=False, map_location='cpu')
    if saved['signature'] != expected_signature:
        raise ValueError('Unexpected checkpoint signature')
    if source != last and (saved['step'] != start or saved['rows'] != origin['rows']):
        raise ValueError('Origin checkpoint does not match its 30k summary')
    shared.seed_all(args.seed + 707)
    learner = AbsorbingLearner(*roles, learner_config(cfg), ARMS[args.arm])
    learner.load_state_dict(saved['learner'])
    replay = Replay(int(cfg.rl.replay_capacity), spec['obs_dim'], len(spec['action_low']), args.seed + 2001)
    replay.load_state_dict(saved['replay'])
    rng = np.random.default_rng(args.seed + 2002)
    rng.bit_generator.state = saved['rng']
    shared.restore_rng(saved['global_rng'])
    step = saved['step']
    rows = saved['rows'] if source == last else []
    if not start <= step <= limit:
        raise ValueError('Requested limit precedes the saved step')
    # Check all four terminated/truncated combinations under shared stochastic draws.
    check = check_terminal_targets(learner, expert['tensors'])
    learner.verify_frozen()
    assert learner.initial_reward_digest == origin['reward_digest'] and learner.reference_digest == origin['reference_digest']
    write_json(protocol_path, dict(signature=signature, **protocol))
    env = make_bc_env(cfg)
    try:
        obs, _ = env.reset(seed=protocol['first_reset'])
        if source == last:
            obs = restore(env.env, saved['simulator'])
        del saved

        def save(evaluate):
            learner.verify_frozen()
            assert learner.updates == origin['updates'] + step - start
            assert replay.size == min(step, replay.capacity) and set(replay.arrays) == set(Replay.FIELDS)
            if evaluate:
                with shared.preserved_rng():
                    rows.append(dict(step=step, **{mode: rollout(cfg, learner.actor, mode == 'stochastic',
                                      protocol['eval_seed'], confirm_count) for mode in MODES}))
                shared.event(directory, 'eval', step=step, deterministic=rows[-1]['deterministic']['return_mean'],
                             stochastic=rows[-1]['stochastic']['return_mean'],
                             forward=rows[-1]['stochastic']['forward_mean'],
                             healthy_full=rows[-1]['stochastic']['healthy_full'])
            checkpoint = dict(signature=signature, learner=learner.state_dict(), replay=replay.state_dict(),
                rng=rng.bit_generator.state, global_rng=shared.rng_state(), simulator=snapshot(env.env), step=step, rows=rows)
            if evaluate and step != start:
                shared.torch_write(directory / f'checkpoint_u{step}.pt', checkpoint)
            shared.torch_write(last, checkpoint)
            write_json(directory / 'summary.json', dict(signature=signature, step=step, complete=step == target,
                target_check=check, updates=learner.updates, replay_size=replay.size, rows=rows,
                reward_digest=module_digest(learner.reward), reference_digest=module_digest(learner.reference)))

        if not rows:
            save(evaluate=True)
        elif step == limit:
            # Reconcile a summary after a process stops between the checkpoint and JSON writes.
            save(evaluate=False)
        shared.event(directory, 'resume', step=step, updates=learner.updates, replay_size=replay.size,
                     absorbing_continuation=learner.absorbing_value, target_check=check)
        batch_size, demo_fraction = int(cfg.rl.batch_size), float(cfg.rl.demo_fraction)
        expert_size, expert_batch = len(expert['dataset']), int(cfg.train.batch)
        tensors = expert['tensors']
        while step < limit:
            with torch.no_grad():
                action = learner.actor.sample(torch.as_tensor(obs, dtype=torch.float32)[None])[0][0].numpy()
            following, _, terminated, truncated, _ = env.step(action)
            replay.add(obs, action, following, terminated, truncated)
            step += 1
            obs = env.reset()[0] if terminated or truncated else following
            batch = mixed_batch(replay, tensors, batch_size, demo_fraction, rng, cfg.device)
            idx = torch.as_tensor(rng.integers(expert_size, size=expert_batch))
            stats = learner.update(batch, shared.subset(tensors, idx))
            if step % 1000 == 0 or step == limit:
                if not all(math.isfinite(value) for value in stats.values()):
                    raise FloatingPointError('Nonfinite update')
                shared.event(directory, 'train', step=step, updates=learner.updates,
                             critic_loss=stats['critic_loss'], actor_loss=stats['actor_loss'])
            evaluate = (step - start) % interval == 0
            if evaluate or (step - start) % 2500 == 0:
                save(evaluate)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Verified historical 50k directory referencing the 30k origins')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--seed', type=int, choices=(0, 1, 2), required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--smoke', action='store_true')
    train(parser.parse_args())


if __name__ == '__main__':
    main()
