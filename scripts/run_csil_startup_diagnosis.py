"""Replay seed-0 CSIL starts and diagnose three actor-update checkpoints."""

import argparse
import csv
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from run_csil_single_demo_controls import (
    MODES, Replay, engine, initialize_sarsa, input_record, load_rollout,
    make_bc_env, mixed_batch, module_digest, read_json, shared, verify_inputs, write_json,
)
from reward_benchmark.common import digest
from reward_benchmark.learner import DecoupledLearner
from scripts.audit_bc_action_branches import check_restore, restore, snapshot
from module.coherent import gaussian_kl


ARMS = {"bc4000": 4000, "bc400": 400}
UPDATES = (100, 250, 500)
RESET = 82100
REPEATS = 8


def load_protocol(folder):
    parents = {arm: folder / "jobs" / arm / "s0" / "protocol.json" for arm in ARMS}
    protocols = {arm: read_json(path) for arm, path in parents.items()}
    a, b = protocols.values()
    assert a["native"] == b["native"]
    for role in ("initial_actor", "kl_reference"):
        assert a["roles"][role] == b["roles"][role]
    assert a["roles"]["initial_actor"] == a["roles"]["kl_reference"]
    return parents, protocols


def make_learner(protocol, arm):
    native, roles = protocol["native"]["protocol"], protocol["roles"]
    verify_inputs(list(roles.values()))
    cfg, spec, expert, holdout, _, _, prepared = engine.prepare(OmegaConf.create(native["config"]))
    assert holdout is None and cfg.seed == 0 and cfg.rl.updates_per_step == 1
    assert cfg.rl.learn_after == 1024 and not cfg.rl.refine_reward and cfg.device == "cpu"
    assert digest(prepared["protocol"]) == digest(native) and expert["provenance"]["episode_ids"] == [987]
    assert expert["provenance"]["transitions"] == 1000
    _, reference, _ = engine.load_checkpoint(roles["initial_actor"]["path"])
    state, _, reward = engine.load_checkpoint(roles["reward"]["path"])
    assert state["pretraining"]["provenance"] == expert["provenance"] and state["spec"] == spec
    assert state["pretraining"]["updates"] == ARMS[arm]
    shared.seed_all(707)
    learner = DecoupledLearner(reference, reference, reward, engine.learner_config(cfg))
    prior = protocol["source"]["summary.json"]
    verify_inputs([prior])
    baseline = read_json(prior["path"])
    assert module_digest(learner.actor) == baseline["initial_actor_digest"]
    assert module_digest(learner.critic) == baseline["initial_critic_digest"]
    assert learner.reference_digest == baseline["reference_digest"]
    assert learner.initial_reward_digest == baseline["reward_digest"]
    return cfg, learner, expert["tensors"], baseline["rows"][0]


def train(output, protocols, rollout, smoke):
    points = (1, 2, 3) if smoke else UPDATES
    for arm, protocol in protocols.items():
        cfg, learner, expert, original_start = make_learner(protocol, arm)
        seed = int(cfg.seed)
        shared.seed_all(seed + 909)
        replay = Replay(int(cfg.rl.replay_capacity), learner.actor.settings.obs_dim,
                        learner.actor.settings.action_dim, seed + 2001)
        rng = np.random.default_rng(seed + 2002)
        if smoke:
            cfg.rl.critic_pretrain, cfg.rl.learn_after = 2, 5
        initialize_sarsa(cfg, expert, learner, rng)
        save = output / arm
        save.mkdir(exist_ok=True)
        rows = []
        for mode in MODES:
            result = rollout(cfg, learner.actor, mode == "stochastic", cfg.eval.seed, cfg.eval.episodes)
            assert result == original_start[mode]
        env = make_bc_env(cfg)
        try:
            obs, _ = env.reset(seed=300000)
            for step in range(1, int(cfg.rl.learn_after) + points[-1]):
                with torch.no_grad():
                    action = learner.actor.sample(torch.as_tensor(obs, dtype=torch.float32)[None])[0][0].numpy()
                following, _, term, trunc, _ = env.step(action)
                replay.add(obs, action, following, term, trunc)
                obs = env.reset()[0] if term or trunc else following
                if step < cfg.rl.learn_after:
                    continue
                batch = mixed_batch(replay, expert, int(cfg.rl.batch_size), float(cfg.rl.demo_fraction), rng, cfg.device)
                idx = torch.as_tensor(rng.integers(len(expert["obs"]), size=int(cfg.train.batch)))
                metrics = learner.update(batch, shared.subset(expert, idx))
                if learner.updates not in points:
                    continue
                assert step == int(cfg.rl.learn_after) - 1 + learner.updates
                learner.verify_frozen()
                checkpoint = save / f"actor_updates_{learner.updates}.pt"
                shared.torch_write(checkpoint, dict(step=step, learner=learner.state_dict()))
                rows.append(dict(step=step, actor_updates=learner.updates, checkpoint=input_record(checkpoint), **metrics))
        finally:
            env.close()
        assert [row["actor_updates"] for row in rows] == list(points)
        write_json(save / "checkpoints.json", rows)
        print(arm, "trained", points, flush=True)


@torch.inference_mode()
def anchors(cfg, reference, smoke):
    states = []
    env = make_bc_env(cfg)
    try:
        validation = check_restore(env.env)
        for seed in range(RESET, RESET + (1 if smoke else 6)):
            obs, _ = env.reset(seed=seed)
            for step in range(101):
                action = reference.deterministic(torch.as_tensor(obs, dtype=torch.float32)[None])[0].numpy()
                if step in (0, 25, 60, 100):
                    states.append((seed, step, snapshot(env.env)))
                obs, _, term, trunc, _ = env.step(action)
                if term or trunc:
                    break
    finally:
        env.close()
    assert states
    return states, validation


@torch.inference_mode()
def branches(cfg, learner, state, noise_seed, repeats, smoke):
    obs0 = torch.as_tensor(state["obs"], dtype=torch.float32)[None]
    start_actions = torch.cat([p.deterministic(obs0) for p in (learner.reference, learner.actor)])
    q0 = learner.q(learner.critic, obs0.expand(2, -1), start_actions).flatten().numpy()
    immediate = learner.reward(obs0.expand(2, -1), start_actions).flatten().numpy()
    envs = [make_bc_env(cfg) for _ in range(2 * repeats)]
    obs = np.empty((len(envs), learner.actor.settings.obs_dim), dtype=np.float32)
    totals = np.zeros((len(envs), 7))
    counts = np.zeros(len(envs), dtype=int)
    terms = np.zeros(len(envs), dtype=bool)
    truncs = np.zeros(len(envs), dtype=bool)
    gamma = float(cfg.gamma)
    generator = torch.Generator().manual_seed(noise_seed)
    try:
        for i, env in enumerate(envs):
            env.reset(seed=noise_seed)
            obs[i] = restore(env.env, state)
        active = list(range(len(envs)))
        horizon = 10 if smoke else int(cfg.env.max_episode_steps) - state["elapsed_steps"]
        for t in range(horizon):
            if not active:
                break
            x = torch.from_numpy(obs[active])
            if t == 0:
                action = start_actions[[i // repeats for i in active]]
                penalty = torch.zeros(len(active))
            else:
                noise = torch.randn((repeats, learner.actor.settings.action_dim), generator=generator)
                action, logp, _ = learner.actor.sample(x, noise[[i % repeats for i in active]])
                penalty = learner.beta_raw * learner.policy_penalty(x, action, logp).flatten()
            learned = (learner.reward(x, action).flatten() - penalty).numpy()
            next_active = []
            for j, i in enumerate(active):
                obs[i], true, term, trunc, info = envs[i].step(action[j].numpy())
                forward = float(info["reward_forward"])
                totals[i, :5] += (gamma**t * learned[j], gamma**t * true, true, forward,
                                  forward if t < 100 else 0.)
                counts[i] += 1
                terms[i], truncs[i] = term, trunc
                if not (term or trunc):
                    next_active.append(i)
            active = next_active
        censored = np.flatnonzero(~terms)
        if len(censored):
            x = torch.from_numpy(obs[censored])
            # Repeat-indexed noise pairs the continuation estimate for surviving branches.
            noise = torch.randn((32, repeats, learner.actor.settings.action_dim), generator=generator)
            noise = noise[:, censored % repeats, :].reshape(-1, learner.actor.settings.action_dim)
            x_rep = x.repeat(32, 1)
            a, lp, _ = learner.actor.sample(x_rep, noise)
            tail = learner.q(learner.target, x_rep, a).flatten() - learner.beta_raw * learner.policy_penalty(x_rep, a, lp).flatten()
            if learner.future_bound is not None:
                tail = tail.clamp_max(learner.future_bound)
            totals[censored, 5] = gamma**counts[censored] * tail.reshape(32, -1).mean(0).numpy()
        totals[:, 6] = totals[:, 0] + totals[:, 5]
    finally:
        for env in envs:
            env.close()
    if not smoke:
        assert (terms | truncs).all()
    return [dict(first_action=label, repetition=i % repeats, q=float(q0[i // repeats]),
                 immediate_reward=float(immediate[i // repeats]), length=int(counts[i]),
                 terminated=bool(terms[i]), truncated=bool(truncs[i]),
                 survived_100=bool(counts[i] > 100 or (counts[i] == 100 and not terms[i])),
                 **dict(zip(("learned", "true_discounted", "true_return", "forward",
                             "forward100", "bootstrap", "learned_bootstrap"), totals[i].tolist())))
            for i, label in enumerate(["bc"] * repeats + ["actor"] * repeats)]


def csv_write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(rows):
    keys = ("q", "immediate_reward", "learned", "learned_bootstrap", "true_discounted",
            "true_return", "forward", "forward100", "length", "terminated", "survived_100")
    split = {first: [row for row in rows if row["first_action"] == first] for first in ("bc", "actor")}
    return {f"delta_{key}": float(np.mean([a[key] - b[key] for a, b in zip(split["actor"], split["bc"])]))
            for key in keys}


def agreement(rows, xkey, ykey, x_gap, y_gap):
    eligible = [row for row in rows if abs(row[xkey]) > x_gap and abs(row[ykey]) > y_gap]
    return dict(hits=sum(row[xkey] * row[ykey] > 0 for row in eligible), count=len(eligible))


def audit(output, protocols, rollout, smoke):
    cfg, learner, _, _ = make_learner(protocols["bc4000"], "bc4000")
    states, restoration = anchors(cfg, learner.reference, smoke)
    obs = torch.as_tensor(np.stack([s["obs"] for _, _, s in states]), dtype=torch.float32)
    repeats = 2 if smoke else REPEATS
    evaluations, raw, pairs, summary = [], [], [], []
    for arm, protocol in protocols.items():
        cfg, learner, _, _ = make_learner(protocol, arm)
        modes = {m: rollout(cfg, learner.actor, m == "stochastic", 82300, 2 if smoke else 12) for m in MODES}
        evaluations.append(dict(arm=arm, actor_updates=0, env_steps=0, **modes))
        checks = read_json(output / arm / "checkpoints.json")
        verify_inputs([r["checkpoint"] for r in checks])
        for record in checks:
            cp = torch.load(record["checkpoint"]["path"], map_location="cpu", weights_only=True)
            learner.load_state_dict(cp["learner"])
            learner.actor.eval()
            assert learner.updates == record["actor_updates"] and cp["step"] == record["step"]
            modes = {m: rollout(cfg, learner.actor, m == "stochastic", 82300, 2 if smoke else 12) for m in MODES}
            evaluations.append(dict(arm=arm, actor_updates=learner.updates, env_steps=cp["step"], **modes))
            start, group = len(pairs), []
            for i, (seed, at, state) in enumerate(states):
                trials = branches(cfg, learner, state, 82400 + i, repeats, smoke)
                row = dict(arm=arm, actor_updates=learner.updates, env_steps=cp["step"], reset=seed, at=at)
                raw.extend(dict(**row, **trial) for trial in trials)
                pairs.append(dict(**row, **compare(trials)))
                group.append(trials)
            node = pairs[start:]
            with torch.inference_mode():
                kl = gaussian_kl(learner.actor, learner.reference, obs).flatten().numpy()
                mode_shift = (learner.actor.deterministic(obs) - learner.reference.deterministic(obs)).square().mean().sqrt()
            summary.append(dict(
                arm=arm, actor_updates=learner.updates, env_steps=cp["step"], anchors=len(states),
                kl_median=float(np.median(kl)), kl_p95=float(np.quantile(kl, .95)), action_rmse=float(mode_shift),
                pure_terminal_anchors=sum(all(row["terminated"] for row in trials) for trials in group),
                q_to_learned=agreement(node, "delta_q", "delta_learned_bootstrap", .05, 1.),
                q_to_realized=agreement(node, "delta_q", "delta_learned", .05, 1.),
                learned_to_true=agreement(node, "delta_learned_bootstrap", "delta_true_discounted", 1., 5.),
                learned_to_forward=agreement(node, "delta_learned_bootstrap", "delta_forward100", 1., 5.),
                delta_means={k: float(np.mean([r[k] for r in node])) for k in node[0] if k.startswith("delta_")},
                deterministic=modes["deterministic"]["return_mean"], stochastic=modes["stochastic"]["return_mean"],
            ))
    csv_write(output / "branches.csv", raw)
    csv_write(output / "anchor_pairs.csv", pairs)
    write_json(output / "results.json", dict(episode=987, rl_seed=0, smoke=smoke, repeats=repeats,
        restore=restoration, summary=summary, evaluations=evaluations))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--historic", required=True, type=Path)
    p.add_argument("--helpers", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--analyze-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    parents, protocols = load_protocol(args.historic)
    rollout = load_rollout(args.helpers)
    inputs = [input_record(path) for path in (*parents.values(), Path(__file__),
               args.helpers / "run_single_demo_bc_ablation.py")]
    if args.analyze_only:
        manifest = read_json(args.output / "manifest.json")
        assert manifest == dict(inputs=inputs, smoke=args.smoke)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "manifest.json", dict(inputs=inputs, smoke=args.smoke))
        train(args.output, protocols, rollout, args.smoke)
    audit(args.output, protocols, rollout, args.smoke)
    verify_inputs(inputs)


if __name__ == "__main__":
    main()
