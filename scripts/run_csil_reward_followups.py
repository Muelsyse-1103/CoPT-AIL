"""Paired online refinement and startup tests using the single-demo runner."""

import argparse
from pathlib import Path

import numpy as np
import torch

import run_csil_single_demo_controls as controls
from csil_followup_learner import build_followup
from run_csil_absorbing_ablation import setup
from reward_benchmark.common import digest, input_record, verify_inputs, write_json
from wrappers.fixed_bc_wrapper import make_bc_env, module_digest


def configure(parent, helpers, stage, arm, seed, smoke):
    budget = 8 if smoke else controls.BUDGETS[stage]
    interval = 4 if smoke else controls.INTERVALS[stage]
    cfg, expert, bc, reward, contract = setup(parent, seed, budget, interval, smoke)
    cfg.rl.refine_reward = contract["native"]["config"]["rl"]["refine_reward"] = stage == "refine"
    controls.shared.seed_all(seed + 707)
    learner = build_followup(stage, arm, bc, reward, controls.engine.learner_config(cfg),
                             2 if smoke else controls.PREWARM_UPDATES)
    contract["inputs"].extend(input_record(path) for path in (
        Path(__file__), Path(controls.__file__), Path(__file__).with_name("csil_followup_learner.py"),
        helpers / "run_single_demo_bc_ablation.py"))
    contract.update(stage=stage, arm=arm, smoke=smoke, planned_restart=None,
                    critic_only_updates=getattr(learner, "critic_only_updates", 0))
    return cfg, expert, learner, contract


def run(parent, helpers, output, stage, arm, seed, smoke=False, resume=False, stop_after=None):
    cfg, expert, learner, contract = configure(parent, helpers, stage, arm, seed, smoke)
    rollout = controls.load_rollout(helpers)
    shared = controls.shared
    signature = digest(contract)
    directory = output / stage / arm / f"s{seed}"
    last = directory / "last.pt"
    if directory.exists() and any(directory.iterdir()) and not (resume and last.is_file()):
        raise FileExistsError(f"Pass --resume for existing checkpoint: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    step, rows, resets = 0, [], []
    shared.seed_all(seed + 909)
    replay = controls.Replay(int(cfg.rl.replay_capacity), learner.actor.settings.obs_dim,
                             learner.actor.settings.action_dim, seed + 2001)
    rng = np.random.default_rng(seed + 2002)
    initial = dict(actor=module_digest(learner.actor), reward=module_digest(learner.reward),
                   reference=module_digest(learner.reference), critic_before_sarsa=module_digest(learner.critic))
    if last.is_file():
        saved = torch.load(last, map_location=cfg.device, weights_only=False)
        if saved["signature"] != signature:
            raise ValueError("Checkpoint provenance or control differs")
        learner.load_state_dict(saved["learner"])
        replay.load_state_dict(saved["replay"])
        rng.bit_generator.state = saved["data_rng"]
        shared.restore_rng(saved["global_rng"])
        step, rows, resets = saved["step"], saved["rows"], saved["resets"]
        initial = saved["initial"]
    else:
        controls.initialize_sarsa(cfg, expert, learner, rng)
        initial["critic_after_sarsa"] = module_digest(learner.critic)
    limit = cfg.rl.steps if stop_after is None else stop_after
    if not step <= limit <= cfg.rl.steps or (limit != cfg.rl.steps and limit % cfg.eval.interval):
        raise ValueError("Stop at an evaluation step inside the declared budget")
    write_json(directory / "protocol.json", dict(signature=signature, **contract))
    critic_only = contract["critic_only_updates"]

    def save():
        actor_updates = max(0, learner.updates - critic_only)
        actor_hash = module_digest(learner.actor)
        if stage == "warmup" and actor_updates == 0:
            assert actor_hash == initial["actor"] and not learner.actor_optimizer.state
        with shared.preserved_rng():
            result = {mode: rollout(cfg, learner.actor, mode == "stochastic", cfg.eval.seed, cfg.eval.episodes)
                      for mode in controls.MODES}
        rows.append(dict(step=step, actor_updates=actor_updates, actor_digest=actor_hash, **result))
        learner.verify_frozen()
        verify_inputs(contract["inputs"])
        shared.torch_write(directory / f"policy_u{step}.pt", dict(
            actor=learner.actor.state_dict(), actor_architecture=learner.actor.architecture_settings(),
            actor_observation=learner.actor.observation_settings(), step=step, actor_updates=actor_updates,
        ))
        if stage == "refine":
            shared.torch_write(directory / f"reward_u{step}.pt", learner.reward.state_dict())
        shared.torch_write(last, dict(signature=signature, learner=learner.state_dict(), replay=replay.state_dict(),
            step=step, rows=rows, initial=initial, resets=resets, data_rng=rng.bit_generator.state,
            global_rng=shared.rng_state()))
        write_json(directory / "summary.json", dict(signature=signature, step=step, rows=rows, initial=initial,
            resets=resets, updates=learner.updates, complete=step == cfg.rl.steps,
            reward_digest=module_digest(learner.reward), reference_digest=module_digest(learner.reference),
            replay_fields=list(replay.arrays)))
        shared.event(directory, "eval", step=step, actor_updates=actor_updates, **{
            mode: {k: v for k, v in result[mode].items() if k != "episodes"} for mode in controls.MODES})

    if not rows:
        save()
    if step == limit:
        return
    env = make_bc_env(cfg)
    try:
        reset = seed + 300000 + step
        resets.append(dict(step=step, seed=reset))
        obs, _ = env.reset(seed=reset)
        while step < limit:
            with torch.no_grad():
                x = torch.as_tensor(obs, dtype=torch.float32, device=cfg.device)[None]
                action = learner.actor.sample(x)[0][0].cpu().numpy()
            following, _, term, trunc, _ = env.step(action)
            replay.add(obs, action, following, term, trunc)
            obs = env.reset()[0] if term or trunc else following
            step += 1
            if step >= cfg.rl.learn_after:
                batch = controls.mixed_batch(replay, expert, int(cfg.rl.batch_size),
                                             float(cfg.rl.demo_fraction), rng, cfg.device)
                idx = torch.as_tensor(rng.integers(len(expert["obs"]), size=int(cfg.train.batch)), device=cfg.device)
                stats = learner.update(batch, shared.subset(expert, idx))
                if step % cfg.rl.log_every == 0:
                    shared.event(directory, "train", step=step, **stats)
            warmup_boundary = stage == "warmup" and step == cfg.rl.learn_after - 1 + critic_only
            if step % cfg.eval.interval == 0 or step == limit or warmup_boundary:
                save()
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--helpers", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=("refine", "warmup"), required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int)
    args = p.parse_args()
    if args.arm not in controls.STAGE_ARMS[args.stage]:
        p.error("Arm does not belong to this stage")
    run(args.parent, args.helpers, args.output, args.stage, args.arm, args.seed,
        args.smoke, args.resume, args.stop_after)
