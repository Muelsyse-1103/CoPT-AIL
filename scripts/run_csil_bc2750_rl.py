"""Train with the frozen BC2750 reward under the verified BC4000 RL recipe."""

import argparse
from pathlib import Path

import numpy as np
import torch

from agent.coherent import Replay, mixed_batch
from csil_reference.experiment import learner_config, load_checkpoint
from reward_benchmark.common import digest, input_record, read_json, verify_inputs, write_json
from reward_benchmark.learner import DecoupledLearner
from scripts import csil_experiment as shared
from scripts.audit_bc_action_branches import restore, snapshot
from scripts.run_csil_terminal_continuation import MODES, load_parent
from wrappers.fixed_bc_wrapper import make_bc_env, module_digest


def train(args):
    torch.set_num_threads(1)
    plan, _, parent, origin, cfg, spec, expert, original_roles, rollout = load_parent(args.source, args.seed)
    screen = read_json(args.screen)
    reward_record = screen['bc_checkpoints']['bc2750']
    verify_inputs([reward_record])
    state, _, reward = load_checkpoint(reward_record['path'])
    pretraining = state['pretraining']
    if (pretraining['updates'] != 2750 or pretraining['provenance'] != expert['provenance']
            or expert['provenance']['episode_ids'] != [987] or state['spec'] != spec
            or state['reward_prior'] != cfg.reward.prior or state['config']['reward'] != parent['native']['protocol']['config']['reward']):
        raise ValueError('BC2750 source is incompatible with the BC4000 training recipe')
    if screen['bc_checkpoints']['bc4000']['sha256'] == reward_record['sha256']:
        raise ValueError('Expected the new BC2750 density')
    target, every, confirm_count = 60000, plan['interval'], plan['confirm_count']
    pretrain, planned_reset = int(cfg.rl.critic_pretrain), plan['start']
    if args.smoke:
        target, every, confirm_count = 10, 5, 2
        pretrain, planned_reset, cfg.rl.learn_after = 2, 5, 1
    limit = target if args.stop_after is None else args.stop_after
    if not 0 < limit <= target or limit % every:
        raise ValueError('Stop at a scheduled evaluation')
    roles = dict(parent['roles'], reward=reward_record)
    protocol = dict(script=input_record(__file__), historical_plan=plan['signature'],
        historical_recipe=parent['native'], historical_roles=parent['roles'], roles=roles,
        expert=expert['provenance'], screen=input_record(args.screen), seed=args.seed, use_steps=target,
        eval_every=every, eval_seed=plan['confirm_seed'], eval_count=confirm_count, smoke=args.smoke,
        simulator_resets=[dict(step=k, seed=300000 + k + args.seed) for k in (0, planned_reset)])
    signature = digest(protocol)
    root = args.output / 'jobs' / f's{args.seed}'
    root.mkdir(parents=True, exist_ok=True)
    last = root / 'last.pt'
    if any(root.iterdir()) and not args.resume:
        raise FileExistsError(f'Pass --resume for existing job: {root}')
    saved_protocol = root / 'protocol.json'
    if saved_protocol.exists() and read_json(saved_protocol) != dict(signature=signature, **protocol):
        raise ValueError('Resume protocol differs')
    shared.seed_all(args.seed + 707)
    learner = DecoupledLearner(original_roles[0], original_roles[1], reward, learner_config(cfg))
    initial = dict(initial_actor_digest=module_digest(learner.actor), initial_critic_digest=module_digest(learner.critic),
                   reference_digest=learner.reference_digest, reward_digest=learner.initial_reward_digest)
    assert all(initial[key] == origin[key] for key in ('initial_actor_digest', 'initial_critic_digest', 'reference_digest'))
    assert initial['reward_digest'] != origin['reward_digest']
    shared.seed_all(args.seed + 909)
    replay = Replay(int(cfg.rl.replay_capacity), spec['obs_dim'], len(spec['action_low']), args.seed + 2001)
    rng = np.random.default_rng(args.seed + 2002)
    tensors, step, rows = expert['tensors'], 0, []
    resume = last.exists()
    if resume:
        saved = torch.load(last, map_location='cpu', weights_only=False)
        if saved['signature'] != signature or saved['initial'] != initial:
            raise ValueError('Checkpoint does not match the initial roles')
        learner.load_state_dict(saved['learner'])
        replay.load_state_dict(saved['replay'])
        rng.bit_generator.state = saved['rng']
        shared.restore_rng(saved['global_rng'])
        step, rows = saved['step'], saved['rows']
    else:
        examples = {k: v.clone() for k, v in tensors.items()}
        unknown = ~examples['next_action_known']
        with torch.no_grad():
            examples['next_actions'][unknown] = learner.reference.deterministic(examples['next_obs'][unknown])
        for _ in range(pretrain):
            idx = torch.as_tensor(rng.integers(len(examples['obs']), size=int(cfg.train.batch)))
            learner.pretrain_step(shared.subset(examples, idx))
        learner.finish_pretraining()
        shared.event(root, 'critic_pretrained', updates=pretrain)
    if not 0 <= step <= limit:
        raise ValueError('Requested limit precedes the checkpoint')
    write_json(saved_protocol, dict(signature=signature, **protocol))
    env = make_bc_env(cfg)
    try:
        obs, _ = env.reset(seed=300000 + args.seed)
        if resume:
            obs = restore(env.env, saved['simulator'])
            del saved

        def save(evaluate):
            learner.verify_frozen()
            assert replay.size == step and set(replay.arrays) == set(Replay.FIELDS)
            assert learner.updates == max(0, step - int(cfg.rl.learn_after) + 1)
            if evaluate:
                with shared.preserved_rng():
                    rows.append(dict(step=step, **{mode: rollout(cfg, learner.actor, mode == 'stochastic',
                                      protocol['eval_seed'], confirm_count) for mode in MODES}))
                d, s = (rows[-1][mode] for mode in MODES)
                shared.event(root, 'eval', step=step, deterministic=d['return_mean'], stochastic=s['return_mean'],
                             forward=s['forward_mean'], early=s['fall_by_50'], healthy_full=s['healthy_full'])
            checkpoint = dict(signature=signature, learner=learner.state_dict(), replay=replay.state_dict(),
                rng=rng.bit_generator.state, global_rng=shared.rng_state(), simulator=snapshot(env.env),
                step=step, rows=rows, initial=initial)
            if evaluate and step:
                shared.torch_write(root / f'checkpoint_u{step}.pt', checkpoint)
            shared.torch_write(last, checkpoint)
            write_json(root / 'summary.json', dict(signature=signature, complete=step == target, step=step,
                replay_size=replay.size, updates=learner.updates, rows=rows, **initial))

        if not rows:
            save(evaluate=True)
        elif step == limit:
            save(evaluate=False)
        while step < limit:
            with torch.no_grad():
                action = learner.actor.sample(torch.as_tensor(obs, dtype=torch.float32)[None])[0][0].numpy()
            following, _, terminated, truncated, _ = env.step(action)
            replay.add(obs, action, following, terminated, truncated)
            step += 1
            obs = env.reset()[0] if terminated or truncated else following
            if step >= cfg.rl.learn_after:
                batch = mixed_batch(replay, tensors, int(cfg.rl.batch_size), float(cfg.rl.demo_fraction), rng, cfg.device)
                idx = torch.as_tensor(rng.integers(len(expert['dataset']), size=int(cfg.train.batch)))
                stats = learner.update(batch, shared.subset(tensors, idx))
                if step % 1000 == 0:
                    shared.event(root, 'train', step=step, updates=learner.updates, critic_loss=stats['critic_loss'],
                                 reward_loss=stats.get('reward_loss'))
            if step == planned_reset:
                obs, _ = env.reset(seed=300000 + args.seed + step)
                shared.event(root, 'matched_reset', step=step, seed=300000 + args.seed + step)
            evaluate = step % every == 0
            if evaluate or step % 2500 == 0:
                save(evaluate)
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--screen', type=Path, default=Path('artifacts/csil_reward_snapshot_screen_20261116/results.json'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, required=True, choices=(0, 1, 2))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--smoke', action='store_true')
    train(parser.parse_args())
