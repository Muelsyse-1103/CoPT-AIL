"""Evaluate historical controls, reward-tail probes, and actor-update-matched starts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

import run_csil_single_demo_controls as run
from csil_reference.models import build_actor
from run_csil_absorbing_ablation import ROOT
from reward_benchmark.common import digest, input_record, read_json, verify_inputs, write_json
from wrappers.fixed_bc_wrapper import module_digest


MODES = run.MODES
METRICS = ("return_mean", "forward_mean", "length_mean", "fall_by_50", "healthy_full")
AUDIT = ROOT / "artifacts/csil_reward_50k_audit_20261114"


def csv_write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_job(output, stage, arm, seed):
    folder = output / stage / arm / f"s{seed}"
    protocol = read_json(folder / "protocol.json")
    verify_inputs(protocol["inputs"])
    assert digest({k: v for k, v in protocol.items() if k != "signature"}) == protocol["signature"]
    native = protocol["native"]
    assert native["train"]["episode_ids"] == [987] and native["train"]["transitions"] == 1000
    assert len(native["sources"]) == 22
    assert all(input_record(ROOT / p)["sha256"] == h for p, h in native["sources"].items())
    summary = read_json(folder / "summary.json")
    saved = torch.load(folder / "last.pt", weights_only=False, map_location="cpu")
    assert summary["complete"] and summary["step"] == saved["step"] == run.BUDGETS[stage]
    assert summary["signature"] == saved["signature"] == protocol["signature"]
    assert summary["rows"] == saved["rows"] and summary["initial"] == saved["initial"]
    assert saved["replay"]["size"] == saved["step"] and set(saved["replay"]["arrays"]) == set(run.Replay.FIELDS)
    assert summary["updates"] == saved["learner"]["updates"] == saved["step"] - 1023
    assert summary["reference_digest"] == saved["learner"]["reference_digest"] == saved["initial"]["reference"]
    assert saved["resets"] == summary["resets"]
    expected_resets = [dict(step=0, seed=300000+seed)]
    if stage == "constant":
        expected_resets.append(dict(step=30000, seed=330000+seed))
    assert saved["resets"] == expected_resets
    assert bool(saved["learner"]["reward_optimizer"]) == (stage == "refine")
    return folder, protocol, summary, saved


def policy(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    actor = build_actor(state["actor_architecture"], state["actor_observation"], state["actor"]).eval()
    return state, actor


def metrics_rows(arm, seed, step, row):
    return [dict(arm=arm, seed=seed, step=step, mode=mode, **{k: row[mode][k] for k in METRICS})
            for mode in MODES]


def totals(rows):
    result = {}
    for arm, mode, step in sorted({(r["arm"], r["mode"], r["step"]) for r in rows}):
        selected = [r for r in rows if r["arm"] == arm and r["mode"] == mode and r["step"] == step]
        assert len(selected) == 3 and {r["seed"] for r in selected} == {0, 1, 2}
        result.setdefault(arm, {}).setdefault(mode, {})[str(step)] = {
            **{key: float(np.mean([r[key] for r in selected])) for key in METRICS},
            "return_sd": float(np.std([r["return_mean"] for r in selected], ddof=1)),
        }
    return result


def compare_constant(output, historical, rollout):
    old_plan = read_json(historical / "plan.json")
    old_verified = read_json(historical / "verification.json")
    assert old_verified["verified"] and old_plan["signature"] == old_verified["plan"]
    evidence = next(r for r in old_verified["outputs"] if Path(r["path"]).name == "confirmation.json")
    verify_inputs([evidence])
    baseline = read_json(evidence["path"])
    curves, tasks = [], []
    constant = []
    for seed in range(3):
        folder, protocol, summary, saved = verify_job(output, "constant", "constant", seed)
        old = historical / "jobs" / "bc4000" / f"s{seed}"
        old_protocol = read_json(old / "protocol.json")
        old_origin = read_json(old_protocol["source"]["summary.json"]["path"])
        verify_inputs([old_protocol["source"]["summary.json"]])
        expected_config = old_protocol["native"]["protocol"]["config"]
        cfg = OmegaConf.create(protocol["native"]["config"])
        assert protocol["roles"] == old_protocol["roles"]
        original_cfg = OmegaConf.to_container(cfg, resolve=True)
        original_cfg["rl"]["steps"] = expected_config["rl"]["steps"]
        assert original_cfg == expected_config
        assert summary["initial"]["actor"] == old_origin["initial_actor_digest"]
        assert summary["initial"]["reference"] == old_origin["reference_digest"]
        assert summary["initial"]["critic_before_sarsa"] == old_origin["initial_critic_digest"]
        assert summary["rows"][0] == old_origin["rows"][0]
        raw = protocol["raw_expert_mean"]
        constant.append(raw)
        assert list(saved["learner"]["reward"]) == ["value"] and float(saved["learner"]["reward"]["value"]) == raw
        assert raw > 0
        for arm, rows in (("constant", summary["rows"]), ("bc4000", read_json(old / "summary.json")["rows"])):
            assert [r["step"] for r in rows] == list(range(0, 50001, 5000))
            for row in rows:
                curves.extend(metrics_rows(arm, seed, row["step"], row))
        for step in (30000, 35000, 40000, 45000, 50000):
            old_row = next(r for r in baseline["rows"] if (r["arm"], r["seed"], r["step"]) == ("bc4000", seed, step))
            path = folder / f"policy_u{step}.pt"
            state = torch.load(path, weights_only=True, map_location="cpu")
            assert state["step"] == step
            if step == 50000:
                assert all(torch.equal(v, saved["learner"]["actor"][k]) for k, v in state["actor"].items())
            tasks.append((seed, step, cfg, path, old_row))

    def compare(task):
        seed, step, cfg, path, old_row = task
        _, actor = policy(path)
        evaluation = {mode: rollout(cfg, actor, mode == "stochastic", old_plan["confirm_seed"],
                                    old_plan["confirm_count"]) for mode in MODES}
        return old_row, dict(arm="constant", seed=seed, step=step, checkpoint=input_record(path), **evaluation)

    with ThreadPoolExecutor(max_workers=3) as worker:
        confirmation = [row for pair in worker.map(compare, tasks) for row in pair]
    assert len(set(constant)) == 1
    rows = [r for item in confirmation for r in metrics_rows(item["arm"], item["seed"], item["step"], item)]
    csv_write(output / "constant_training.csv", curves)
    csv_write(output / "constant_confirmation.csv", rows)
    write_json(output / "constant_result.json", dict(
        constant_raw=constant[0], episode=987, seeds=[0, 1, 2], reset=old_plan["confirm_seed"],
        count=old_plan["confirm_count"], source=evidence, table=totals(rows), confirmation=confirmation,
    ))


def scores(reward, obs, act):
    with torch.inference_mode():
        return torch.cat([reward(x, a) for x, a in zip(obs.split(512), act.split(512))]).flatten().numpy()


def reward_stats(values):
    if len(values) == 0:
        return dict(count=0, mean=None, p01=None, abs_p95=None, negative=None, below_minus5=None)
    return dict(count=len(values), mean=float(np.mean(values)), p01=float(np.quantile(values, .01)),
                abs_p95=float(np.quantile(np.abs(values), .95)), negative=float(np.mean(values < 0)),
                below_minus5=float(np.mean(values < -5)))


def refine_probes(parent, output):
    sys.path.insert(0, str(AUDIT))
    from probe50k import Coverage

    base_cfg, expert, reference, reward, _ = run.setup(parent, 0, 20000, 2500, False)
    coverage = Coverage(expert["obs"].numpy(), reference)
    rng = np.random.default_rng(17701)
    file = AUDIT / "rollouts.npz"
    receipt = next(r for r in read_json(AUDIT / "manifest.json")["outputs"] if Path(r["path"]) == file)
    verify_inputs([receipt])
    pools = {}
    with np.load(file, allow_pickle=False) as z:
        distant = coverage.distance(z["obs"]) > coverage.threshold
        for name, select in (("near", ~distant), ("far", distant)):
            indices = np.flatnonzero(select)
            sample = rng.choice(indices, size=min(4096, len(indices)), replace=False)
            pools[name] = torch.from_numpy(z["obs"][sample]), torch.from_numpy(z["actions"][sample])
    n = len(expert["obs"])
    jitter = torch.randn((n, 8, expert["actions"].shape[-1]), generator=torch.Generator().manual_seed(17702)) * .10
    alternatives = (expert["actions"][:, None, :] + jitter).clamp(-1., 1.)
    xalts = expert["obs"][:, None, :].expand(-1, 8, -1).reshape(n*8, -1)
    rows, replay_rows = [], []
    for seed in range(3):
        for arm in run.STAGE_ARMS["refine"]:
            folder = output / "refine" / arm / f"s{seed}"
            for step in range(0, 20001, 2500):
                reward.load_state_dict(torch.load(folder / f"reward_u{step}.pt", weights_only=True, map_location="cpu"))
                own = scores(reward, expert["obs"], expert["actions"])
                perturbed = scores(reward, xalts, alternatives.reshape(n*8, -1)).reshape(n, 8)
                margin = own[:, None] - perturbed
                for stratum, (obs, actions) in pools.items():
                    rows.append(dict(arm=arm, seed=seed, step=step, stratum=stratum,
                                     expert_margin=float(margin.mean()), expert_preference=float((margin > 0).mean()),
                                     **reward_stats(scores(reward, obs, actions))))
            saved = torch.load(folder / "last.pt", weights_only=False, map_location="cpu")
            replay = saved["replay"]["arrays"]
            assert module_digest(reward) == read_json(folder / "summary.json")["reward_digest"]
            replay_scores = scores(reward, torch.from_numpy(replay["obs"]), torch.from_numpy(replay["actions"]))
            far = coverage.distance(replay["obs"]) > coverage.threshold
            for stratum, take in (("near", ~far), ("far", far)):
                replay_rows.append(dict(arm=arm, seed=seed, stratum=stratum, **reward_stats(replay_scores[take])))
    csv_write(output / "refine_coverage.csv", rows)
    csv_write(output / "refine_replay_coverage.csv", replay_rows)
    return dict(threshold=coverage.threshold, diagnostic_pool=receipt, source=base_cfg.expert.path)


def compare_followup(stage, parent, output, rollout):
    table, rows, aligned, tasks = [], [], [], []
    for seed in range(3):
        jobs = {arm: verify_job(output, stage, arm, seed) for arm in run.STAGE_ARMS[stage]}
        a, b = list(jobs.values())
        assert a[1]["native"]["config"] == b[1]["native"]["config"]
        assert a[2]["initial"] == b[2]["initial"]
        assert a[2]["rows"][0] == b[2]["rows"][0]
        cfg = OmegaConf.create(a[1]["native"]["config"])
        requested_updates = (0, 477, 977, 1977, 3977, 4977)
        for arm, (folder, protocol, summary, saved) in jobs.items():
            for row in summary["rows"]:
                rows.extend([dict(**r, actor_updates=row["actor_updates"])
                             for r in metrics_rows(arm, seed, row["step"], row)])
            if stage == "warmup":
                assert summary["reward_digest"] == summary["initial"]["reward"]
                shift = protocol["critic_only_updates"]
                state_steps = [int(x["step"]) for x in saved["learner"]["actor_optimizer"]["state"].values()]
                assert state_steps and all(x == summary["updates"] - shift for x in state_steps)
                eval_at = {}
                for row in summary["rows"]:
                    eval_at.setdefault(row["actor_updates"], row)
                checkpoints = {u: eval_at[u]["step"] for u in requested_updates}
                # Also report both arms at the same 5k interaction budget.
                checkpoints["env5000"] = 5000
            else:
                assert summary["reward_digest"] != summary["initial"]["reward"]
                checkpoints = {"endpoint": summary["step"]}
            for label, step in checkpoints.items():
                state, actor = policy(folder / f"policy_u{step}.pt")
                row = next(r for r in summary["rows"] if r["step"] == step)
                assert module_digest(actor) == row["actor_digest"] and state["actor_updates"] == row["actor_updates"]
                tasks.append((arm, seed, step, label, actor, cfg, row["actor_updates"]))

    def confirm(task):
        arm, seed, step, label, actor, cfg, updates = task
        evaluation = {mode: rollout(cfg, actor, mode == "stochastic", 80000, 12) for mode in MODES}
        return dict(arm=arm, seed=seed, step=step, label=label, actor_updates=updates, **evaluation)

    with ThreadPoolExecutor(max_workers=3) as worker:
        confirmation = list(worker.map(confirm, tasks))
    for row in confirmation:
        reduced = metrics_rows(row["arm"], row["seed"], row["step"], row)
        if row["label"] in ("endpoint", "env5000"):
            table.extend(reduced)
        if stage == "warmup":
            aligned.extend(dict(**r, comparison=row["label"], actor_updates=row["actor_updates"]) for r in reduced)
    csv_write(output / f"{stage}_training.csv", rows)
    csv_write(output / f"{stage}_endpoints.csv", table)
    result = dict(stage=stage, episode=987, seeds=[0, 1, 2], table=totals(table), confirmation=confirmation)
    if stage == "refine":
        result["coverage"] = refine_probes(parent, output)
    else:
        csv_write(output / "warmup_actor_aligned.csv", aligned)
    write_json(output / f"{stage}_result.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=run.STAGE_ARMS, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--helpers", type=Path, required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--historical", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    evaluator = run.load_rollout(args.helpers)
    if args.stage == "constant":
        if args.historical is None:
            p.error("--historical is required for the constant control")
        compare_constant(args.output, args.historical, evaluator)
    else:
        compare_followup(args.stage, args.parent, args.output, evaluator)
