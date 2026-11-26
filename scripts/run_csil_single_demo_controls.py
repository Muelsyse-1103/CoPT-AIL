"""Isolated CSIL controls on the original BC4000 and expert episode 987."""

import argparse
import importlib
from pathlib import Path
import sys

import numpy as np
import torch

from run_csil_absorbing_ablation import (
    MODES, Replay, digest, engine, input_record, make_bc_env, mixed_batch, module_digest,
    read_json, setup, shared, verify_inputs, write_json,
)
from reward_benchmark.learner import DecoupledLearner


STAGE_ARMS = {
    "constant": ("constant",),
    "refine": ("original", "tangent"),
    "warmup": ("immediate", "critic_first"),
}
BUDGETS = {"constant": 50000, "refine": 20000, "warmup": 7000}
INTERVALS = {"constant": 5000, "refine": 2500, "warmup": 500}
PREWARM_UPDATES = 1000


class ExpertMeanReward(torch.nn.Module):
    def __init__(self, source, value):
        super().__init__()
        self.register_buffer("value", value.detach().clone().reshape(()))
        self.definition = source.distribution_settings()
        self.observation = source.observation_settings()
        self.prior, self.scale = source.prior, source.scale

    def forward(self, obs, actions):
        return self.value.expand(*obs.shape[:-1], 1)

    def distribution_settings(self):
        return {**self.definition, "ablation": "expert_mean"}

    def observation_settings(self):
        return self.observation


def load_rollout(helpers):
    sys.path.insert(0, str(helpers))
    return importlib.import_module("run_single_demo_bc_ablation").rollout


def configure(parent, helpers, stage, arm, seed, smoke):
    budget, every = (8, 4) if smoke else (BUDGETS[stage], INTERVALS[stage])
    cfg, expert, bc, reward, contract = setup(parent, seed, budget, every, smoke)
    # The historical ledger records this metadata as 400 although the reward
    # and both policy roles are all the explicitly loaded BC4000 checkpoint.
    cfg.rl.checkpoint_update = contract["native"]["config"]["rl"]["checkpoint_update"] = (
        read_json(parent)["native"]["protocol"]["config"]["rl"]["checkpoint_update"])
    for name in ("run_single_demo_bc_ablation.py", "continue_single_demo_reward_rl.py"):
        contract["inputs"].append(input_record(helpers / name))
    contract["inputs"].append(input_record(__file__))
    contract.update(stage=stage, arm=arm, smoke=smoke,
                    planned_restart=30000 if stage == "constant" and not smoke else None)
    shared.seed_all(seed + 707)
    learner = DecoupledLearner(bc, bc, reward, engine.learner_config(cfg))
    if stage == "constant":
        with torch.no_grad():
            value = reward(expert["obs"], expert["actions"]).mean()
        if not torch.isfinite(value) or float(value) <= 0:
            raise ValueError("The fixed demonstration mean must be positive for this survival control")
        learner.reward = ExpertMeanReward(reward, value)
        learner.reward_contract = (learner.reward.distribution_settings(), learner.reward.scale,
                                   learner.reward.observation_settings())
        learner.initial_reward_digest = module_digest(learner.reward)
        contract["raw_expert_mean"] = float(value)
    return cfg, expert, learner, contract


def initialize_sarsa(cfg, expert, learner, rng):
    with torch.no_grad():
        unknown = ~expert["next_action_known"]
        expert["next_actions"][unknown] = learner.reference.deterministic(expert["next_obs"][unknown])
    for _ in range(int(cfg.rl.critic_pretrain)):
        idx = torch.as_tensor(rng.integers(len(expert["obs"]), size=int(cfg.train.batch)), device=cfg.device)
        learner.pretrain_step(shared.subset(expert, idx))
    learner.finish_pretraining()


def run(parent, helpers, output, stage, arm, seed, smoke=False, resume=False, stop_after=None):
    cfg, expert, learner, contract = configure(parent, helpers, stage, arm, seed, smoke)
    rollout = load_rollout(helpers)
    signature = digest(contract)
    directory = output / stage / arm / f"s{seed}"
    last = directory / "last.pt"
    if directory.exists() and any(directory.iterdir()) and not (resume and last.is_file()):
        raise FileExistsError(f"Pass --resume for an existing job: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    step, rows, resets = 0, [], []
    shared.seed_all(seed + 909)
    replay = Replay(int(cfg.rl.replay_capacity), learner.actor.settings.obs_dim, learner.actor.settings.action_dim, seed + 2001)
    rng = np.random.default_rng(seed + 2002)
    initial = dict(actor=module_digest(learner.actor), reference=module_digest(learner.reference),
                   critic_before_sarsa=module_digest(learner.critic))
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
        initialize_sarsa(cfg, expert, learner, rng)
        initial["critic_after_sarsa"] = module_digest(learner.critic)
    limit = int(cfg.rl.steps if stop_after is None else stop_after)
    if not step <= limit <= cfg.rl.steps or (limit != cfg.rl.steps and limit % cfg.eval.interval):
        raise ValueError("Stop at an evaluation step inside the declared budget")
    write_json(directory / "protocol.json", dict(signature=signature, **contract))

    def save():
        with shared.preserved_rng():
            result = {mode: rollout(cfg, learner.actor, mode == "stochastic", cfg.eval.seed, cfg.eval.episodes)
                      for mode in MODES}
        rows.append(dict(step=step, **result))
        learner.verify_frozen()
        verify_inputs(contract["inputs"])
        shared.torch_write(directory / f"policy_u{step}.pt", dict(
            actor=learner.actor.state_dict(), actor_architecture=learner.actor.architecture_settings(),
            actor_observation=learner.actor.observation_settings(), step=step,
        ))
        shared.torch_write(last, dict(signature=signature, learner=learner.state_dict(), replay=replay.state_dict(),
            step=step, rows=rows, initial=initial, resets=resets, data_rng=rng.bit_generator.state,
            global_rng=shared.rng_state()))
        write_json(directory / "summary.json", dict(signature=signature, step=step, rows=rows, initial=initial,
            resets=resets, updates=learner.updates, complete=step == cfg.rl.steps,
            reward_digest=module_digest(learner.reward), reference_digest=module_digest(learner.reference),
            replay_fields=list(replay.arrays)))
        shared.event(directory, "eval", step=step, **{
            mode: {k: v for k, v in result[mode].items() if k != "episodes"} for mode in MODES})

    if not rows:
        save()
    if step == limit:
        return
    env = make_bc_env(cfg)

    def reset_segment():
        reset = seed + 300000 + step
        resets.append(dict(step=step, seed=reset))
        return env.reset(seed=reset)[0]

    try:
        obs = reset_segment()
        while step < limit:
            with torch.no_grad():
                x = torch.as_tensor(obs, dtype=torch.float32, device=cfg.device)[None]
                action = learner.actor.sample(x)[0][0].cpu().numpy()
            following, _, term, trunc, _ = env.step(action)
            replay.add(obs, action, following, term, trunc)
            obs = env.reset()[0] if term or trunc else following
            step += 1
            if step >= cfg.rl.learn_after:
                batch = mixed_batch(replay, expert, int(cfg.rl.batch_size), float(cfg.rl.demo_fraction), rng, cfg.device)
                idx = torch.as_tensor(rng.integers(len(expert["obs"]), size=int(cfg.train.batch)), device=cfg.device)
                stats = learner.update(batch, shared.subset(expert, idx))
                if step % cfg.rl.log_every == 0:
                    shared.event(directory, "train", step=step, **stats)
            if step % cfg.eval.interval == 0 or step == limit:
                save()
            if step == contract["planned_restart"] and step < limit:
                env.close()
                env = make_bc_env(cfg)
                obs = reset_segment()
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--helpers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", required=True, choices=STAGE_ARMS)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", required=True, type=int, choices=(0, 1, 2))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    if args.arm not in STAGE_ARMS[args.stage]:
        parser.error("Arm does not belong to this stage")
    run(args.parent, args.helpers, args.output, args.stage, args.arm, args.seed,
        args.smoke, args.resume, args.stop_after)


if __name__ == "__main__":
    main()
