"""Paired single-demo CSIL runs that vary only the terminal Bellman continuation."""

import argparse
from math import isfinite
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from omegaconf import OmegaConf
import torch

from agent.coherent import Replay, mixed_batch
from csil_reference import experiment as engine
from reward_benchmark.common import digest, input_record, read_json, verify_inputs, write_json
from reward_benchmark.learner import DecoupledLearner
from scripts import csil_experiment as shared
from wrappers.fixed_bc_wrapper import make_bc_env, module_digest


ARMS = {"zero": 0.0, "absorbing": -1.0}
MODES = ("deterministic", "stochastic")
CONFIRM_RESET = 79000
CONFIRM_COUNT = 12


class AbsorbingLearner(DecoupledLearner):
    def __init__(self, initial_actor, kl_reference, reward, config, absorbing_reward):
        super().__init__(initial_actor, kl_reference, reward, config)
        if not isfinite(absorbing_reward) or absorbing_reward > 0:
            raise ValueError("Expected a finite nonpositive per-step absorbing reward")
        self.absorbing_value = absorbing_reward / (1 - config["gamma"])

    @torch.no_grad()
    def target_values(self, batch):
        target = super().target_values(batch)
        if not self.absorbing_value:
            return target
        return target + self.cfg["gamma"] * batch["terminated"] * self.absorbing_value


def setup(parent, seed, budget, every, smoke):
    published = read_json(parent)
    native = published["native"]["protocol"]
    roles = published["roles"]
    bc = roles["reward"]
    if any(record != bc for record in roles.values()):
        raise ValueError("This ablation requires the same BC source in all three roles")
    expert = input_record(native["train"]["path"])
    verify_inputs([bc, expert])
    cfg = OmegaConf.create(native["config"])
    cfg.seed, cfg.rl.steps, cfg.rl.checkpoint_update = seed, budget, 4000
    cfg.rl.checkpoint_every = cfg.eval.interval = every
    if smoke:
        cfg.rl.critic_pretrain, cfg.rl.learn_after, cfg.rl.replay_capacity = 2, 1, 64
        cfg.rl.batch_size, cfg.train.batch, cfg.eval.episodes = 16, 16, 1
    cfg, spec, train, holdout, _, _, prepared = engine.prepare(cfg)
    protocol = prepared["protocol"]
    state, actor, reward = engine.load_checkpoint(bc["path"], cfg.device)
    if (holdout is not None or cfg.rl.refine_reward or cfg.gamma != 0.99
            or cfg.rl.regularizer != "bc_kl" or cfg.rl.beta_ratio != 0.01
            or not cfg.reference.target_value_bound
            or native["sources"] != protocol["sources"] or state["spec"] != spec
            or state["pretraining"]["updates"] != 4000 or reward.scale != 1 / 3
            or state["pretraining"]["provenance"] != train["provenance"]
            or train["provenance"] != native["train"] or train["provenance"]["sha256"] != expert["sha256"]
            or train["provenance"]["episode_ids"] != [987] or len(train["dataset"]) != 1000
            or train["tensors"]["terminated"].any()):
        raise ValueError("Single-demo BC4000 training contract differs from the published run")
    inputs = [input_record(parent), input_record(__file__), bc, expert]
    return cfg, train["tensors"], actor, reward, dict(native=protocol, roles=roles, inputs=inputs)


def summarize(episodes):
    return dict(
        return_mean=float(np.mean([ep["true_return"] for ep in episodes])),
        forward_mean=float(np.mean([ep["reward_components"]["reward_forward"] for ep in episodes])),
        length_mean=float(np.mean([ep["length"] for ep in episodes])),
        early=sum(ep["terminated"] and ep["length"] <= 50 for ep in episodes),
        full=sum(ep["length"] == 1000 and not ep["terminated"] for ep in episodes),
        count=len(episodes),
    )


def evaluate(cfg, actor, reward):
    return {
        mode: engine.evaluate(cfg, actor, reward, stochastic=mode == "stochastic")["episodes"]
        for mode in MODES
    }


def train(parent, output, arm, seed, budget, every, smoke=False, resume=False, stop_after=None):
    cfg, expert, actor, reward, contract = setup(parent, seed, budget, every, smoke)
    contract.update(arm=arm, absorbing_reward=ARMS[arm], smoke=smoke)
    signature = digest(contract)
    directory = output / arm / f"s{seed}"
    last = directory / "last.pt"
    if directory.exists() and any(directory.iterdir()) and not (resume and last.is_file()):
        raise FileExistsError(f"Use --resume for an existing job: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    shared.seed_all(seed + 707)
    learner = AbsorbingLearner(actor, actor, reward, engine.learner_config(cfg), ARMS[arm])
    shared.seed_all(seed + 909)
    replay = Replay(int(cfg.rl.replay_capacity), actor.settings.obs_dim, actor.settings.action_dim, seed + 2001)
    rng = np.random.default_rng(seed + 2002)
    step, rows, resets = 0, [], []
    if last.is_file():
        state = torch.load(last, map_location=cfg.device, weights_only=False)
        if state["signature"] != signature:
            raise ValueError("Resume protocol changed")
        learner.load_state_dict(state["learner"])
        replay.load_state_dict(state["replay"])
        rng.bit_generator.state = state["data_rng"]
        shared.restore_rng(state["global_rng"])
        step, rows, resets = state["step"], state["rows"], state["resets"]
        initial = state["initial"]
    else:
        with torch.no_grad():
            unknown = ~expert["next_action_known"]
            expert["next_actions"][unknown] = learner.reference.deterministic(expert["next_obs"][unknown])
        for _ in range(int(cfg.rl.critic_pretrain)):
            idx = torch.as_tensor(rng.integers(len(expert["obs"]), size=int(cfg.train.batch)), device=cfg.device)
            learner.pretrain_step(shared.subset(expert, idx))
        learner.finish_pretraining()
        initial = dict(actor=module_digest(learner.actor), critic_after_sarsa=module_digest(learner.critic),
                       reference=learner.reference_digest, reward=learner.initial_reward_digest)
    limit = budget if stop_after is None else stop_after
    if not step <= limit <= budget or (limit != budget and limit % every != 0):
        raise ValueError("Choose a checkpoint step or the full budget")
    write_json(directory / "protocol.json", dict(signature=signature, **contract))

    def save():
        with shared.preserved_rng():
            evaluation = evaluate(cfg, learner.actor, learner.reward)
        rows.append(dict(step=step, episodes=evaluation))
        learner.verify_frozen()
        verify_inputs(contract["inputs"])
        assert set(replay.arrays) == set(Replay.FIELDS)
        assert replay.size == min(step, replay.capacity)
        assert learner.updates == max(0, step - cfg.rl.learn_after + 1) * cfg.rl.updates_per_step
        shared.torch_write(last, dict(signature=signature, learner=learner.state_dict(), replay=replay.state_dict(),
            step=step, rows=rows, resets=resets, initial=initial, data_rng=rng.bit_generator.state,
            global_rng=shared.rng_state()))
        write_json(directory / "summary.json", dict(signature=signature, step=step, complete=step == budget,
            rows=rows, resets=resets, initial=initial, updates=learner.updates, replay_fields=list(replay.arrays),
            reference=module_digest(learner.reference), reward=module_digest(learner.reward)))
        shared.event(directory, "eval", step=step, **{mode: summarize(evaluation[mode]) for mode in MODES})

    if not rows:
        save()
    if step == limit:
        return
    env = make_bc_env(cfg)
    try:
        reset = seed + 300000 + step
        obs, _ = env.reset(seed=reset)
        resets.append(dict(step=step, seed=reset))
        while step < limit:
            with torch.no_grad():
                x = torch.as_tensor(obs, dtype=torch.float32, device=cfg.device)[None]
                action = learner.actor.sample(x)[0][0].cpu().numpy()
            following, _, terminated, truncated, _ = env.step(action)
            replay.add(obs, action, following, terminated, truncated)
            obs = env.reset()[0] if terminated or truncated else following
            step += 1
            if step >= cfg.rl.learn_after:
                for _ in range(int(cfg.rl.updates_per_step)):
                    batch = mixed_batch(replay, expert, int(cfg.rl.batch_size), float(cfg.rl.demo_fraction), rng, cfg.device)
                    idx = torch.as_tensor(rng.integers(len(expert["obs"]), size=int(cfg.train.batch)), device=cfg.device)
                    stats = learner.update(batch, shared.subset(expert, idx))
                if step % 1000 == 0:
                    shared.event(directory, "train", step=step, **stats)
            if step % every == 0 or step == limit:
                save()
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent-protocol", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--seed", required=True, type=int, choices=(0, 1, 2))
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--every", type=int, default=2500)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.steps < 1 or args.every < 1:
        p.error("Steps and interval must be positive")
    train(args.parent_protocol, args.output, args.arm, args.seed, args.steps, args.every,
          args.smoke, args.resume, args.stop_after)


if __name__ == "__main__":
    main()
