"""CPU-only reward audit on saved policies; never trains or modifies checkpoints.

Replays a few real MuJoCo episodes, then scores those exact transitions with
frozen IQ/BC rewards. Full transition arrays are saved for independent analysis.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fixed_reward.networks import normalize_action, physical_action
from fixed_reward.rewards import BCReward, IQRecoveredReward, read_pretrained
from module.rot import TanhSquashedNormal, TruncatedNormal


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def stats(x):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if not len(x):
        return {"count": 0}
    if not np.isfinite(x).all():
        raise FloatingPointError("Nonfinite diagnostic values")
    return {"count": len(x), "mean": float(x.mean()), "std": float(x.std()),
            "min": float(x.min()), "p05": float(np.quantile(x, .05)),
            "median": float(np.median(x)), "p95": float(np.quantile(x, .95)),
            "max": float(x.max())}


def load_reward(checkpoint):
    header = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload, actor, critic, transform = read_pretrained(checkpoint, header["env_spec"])
    if payload["kind"] == "iq":
        reward = IQRecoveredReward(actor, critic, transform, payload["env_spec"],
                                   payload["gamma"], payload["temperature"])
    else:
        if payload.get("pretraining_method", {}).get("bc_objective") == "mse":
            raise ValueError("MSE checkpoint has no trained reward density")
        reward = BCReward(actor, transform, payload["env_spec"])
    return payload, reward


@torch.no_grad()
def direct_policy(reward):
    def predict(obs):
        x = reward.transform(torch.as_tensor(obs, dtype=torch.float32)[None])
        a = reward.actor.deterministic(x) if isinstance(reward, IQRecoveredReward) else reward.actor(x).mean
        return physical_action(a.numpy()[0], reward.spec)
    return predict


def rollout(spec, predict, seeds):
    env = gym.make(spec["env_id"], max_episode_steps=spec["max_episode_steps"], **spec["env_kwargs"])
    rows = {k: [] for k in ("obs", "actions", "next_obs", "terminated", "truncated", "true_reward", "episode", "t")}
    try:
        for ep, seed in enumerate(seeds):
            obs, _ = env.reset(seed=int(seed))
            for t in range(spec["max_episode_steps"]):
                action = np.clip(predict(obs), env.action_space.low, env.action_space.high).astype(np.float32)
                nxt, true, terminal, trunc, _ = env.step(action)
                for k, v in zip(rows, (obs.copy(), action, nxt.copy(), terminal, trunc, true, ep, t)):
                    rows[k].append(v)
                obs = nxt
                if terminal or trunc:
                    break
    finally:
        env.close()
    return {k: np.asarray(v) for k, v in rows.items()}


@torch.no_grad()
def soft_value(reward, normalized_obs, samples=None, seed=None):
    n, dim = normalized_obs.shape
    noise = reward.noise_bank if samples is None else torch.randn(
        samples, len(reward.spec["action_low"]), generator=torch.Generator().manual_seed(seed))
    k = len(noise)
    expanded = normalized_obs[:, None].expand(n, k, dim).reshape(n * k, dim)
    a, lp, _ = reward.actor.sample(expanded, noise=noise[None].expand(n, -1, -1).reshape(n*k, -1))
    return (reward.critic(expanded, a) - reward.temperature * lp).reshape(n, k).mean(1)


@torch.no_grad()
def score(reward, data):
    output = {}
    for start in range(0, len(data["obs"]), 128):
        sl = slice(start, start + 128)
        obs, act, nxt = [torch.as_tensor(data[k][sl], dtype=torch.float32) for k in ("obs", "actions", "next_obs")]
        terminal = torch.as_tensor(data["terminated"][sl], dtype=torch.bool)
        z = reward.transform(obs)
        actual = reward.reward(obs, act, nxt, terminal[:, None]).reshape(-1)
        values = {"reward": actual, "obs_z_abs_max": z.abs().max(1).values,
                  "action_boundary_fraction": (act.abs() >= .999).float().mean(1)}
        if isinstance(reward, IQRecoveredReward):
            q1, q2 = reward.critic(z, normalize_action(act, reward.spec), both=True)
            q = torch.minimum(q1, q2).reshape(-1)
            v = soft_value(reward, z)
            vn, vn64 = torch.zeros_like(q), torch.zeros_like(q)
            active = ~terminal
            if active.any():
                zn = reward.transform(nxt[active])
                vn[active] = soft_value(reward, zn)
                vn64[active] = soft_value(reward, zn, 64, 314159)
            reconstructed = q - reward.gamma * vn
            if not torch.allclose(reconstructed, actual, atol=2e-4, rtol=1e-5):
                raise AssertionError("Reward decomposition disagrees with production reward")
            values.update(q=q, q_disagreement=(q1-q2).abs().reshape(-1), value=v,
                          discounted_next_value=reward.gamma*vn,
                          advantage=q-v, shaping=v-reward.gamma*vn,
                          reward_mc64=q-reward.gamma*vn64)
        else:
            dist = reward.actor(z)
            unit = normalize_action(act, reward.spec)
            err = unit - dist.loc
            scale = (torch.tensor(reward.spec["action_high"])-torch.tensor(reward.spec["action_low"])) / 2
            if isinstance(dist, TruncatedNormal):
                alpha, beta = (dist.low-dist.loc)/dist.scale, (dist.high-dist.loc)/dist.scale
                normalizer = (dist._phi(beta)-dist._phi(alpha)).clamp_min(dist.eps)
                peak = (-dist.scale.log()-.5*np.log(2*np.pi)-normalizer.log()).sum(1)-scale.log().sum()
                penalty = .5*((unit.clamp(dist.low+dist.eps,dist.high-dist.eps)-dist.loc)/dist.scale).square().sum(1)
                predicted_mean = dist.mean
                floor_fraction = (dist.scale <= np.exp(-5)*1.01).float().mean(1)
            elif isinstance(dist, TanhSquashedNormal):
                # The tanh Jacobian depends on the action, so the old
                # truncated-normal peak-minus-quadratic decomposition does not
                # apply. Define the diagnostic penalty as the exact residual.
                peak = dist.log_prob(dist.mean).sum(1)-scale.log().sum()
                penalty = peak - actual
                predicted_mean = dist.mean
                floor_fraction = (dist.scale <= np.exp(-5)*1.01).float().mean(1)
            else:
                raise TypeError(f"Unsupported BC distribution: {type(dist).__name__}")
            if not torch.allclose(peak-penalty, actual, atol=.05, rtol=2e-5):
                raise AssertionError("BC density decomposition disagrees with production reward")
            values.update(density_peak=peak, standardized_error_penalty=penalty,
                          predicted_std_mean=dist.scale.mean(1), action_mse=(unit-predicted_mean).square().mean(1),
                          std_floor_fraction=floor_fraction)
        for k, v in values.items():
            output.setdefault(k, []).append(v.cpu().numpy())
    return {k: np.concatenate(v) for k, v in output.items()}


def summarize(data, scored, gamma):
    rows = []
    for ep in np.unique(data["episode"]):
        mask = data["episode"] == ep
        r = scored["reward"][mask].astype(np.float64)
        discount = gamma ** data["t"][mask]
        terminal = data["terminated"][mask]
        row = {"episode": int(ep), "length": len(r), "true_return": float(data["true_reward"][mask].sum()),
               "learned_return": float(r.sum()), "discounted_learned_return": float(r@discount),
               "terminated": bool(terminal[-1]), "truncated": bool(data["truncated"][mask][-1]),
               "terminal_reward": float(r[-1]) if terminal[-1] else None,
               "nonterminal_reward_sum": float(r[~terminal].sum()),
               "discounted_terminal_reward": float(r[-1]*discount[-1]) if terminal[-1] else 0.0,
               "reward_abs_gt10_fraction": float((np.abs(r)>10).mean()),
               "reward_abs_gt100_fraction": float((np.abs(r)>100).mean()),
               "clip10_discounted_return": float(np.clip(r,-10,10)@discount),
               "scale001_discounted_return": float((r*.01)@discount)}
        if "reward_mc64" in scored:
            row["mc64_discounted_return"] = float(scored["reward_mc64"][mask]@discount)
            row["discounted_advantage"] = float(scored["advantage"][mask]@discount)
            row["discounted_shaping"] = float(scored["shaping"][mask]@discount)
        rows.append(row)
    out = {"episodes": rows, "components": {k: stats(v) for k, v in scored.items()},
           "terminal_components": {k: stats(v[data["terminated"]]) for k, v in scored.items()},
           "nonterminal_reward": stats(scored["reward"][~data["terminated"]]),
           "obs_any_coordinate_gt5_fraction": float((scored["obs_z_abs_max"]>5).mean())}
    if "reward_mc64" in scored:
        out["mc8_minus_mc64"] = stats(scored["reward"]-scored["reward_mc64"])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT/"runs/mujoco_d4_iq_ppo_v2")
    p.add_argument("--bc-checkpoint", type=Path, action="append", default=[])
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--reset-seed", type=int, default=71000)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.episodes < 1:
        p.error("episodes must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(718)
    seeds = list(range(args.reset_seed,args.reset_seed+args.episodes))
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "reset_seeds": seeds,
              "purpose": "Frozen reward diagnosis; no training or expert-data substitution",
              "versions": {k:importlib.metadata.version(k) for k in ('torch','gymnasium','mujoco','stable-baselines3','numpy')},
              "source_sha256": {str(f.relative_to(ROOT)):digest(f) for f in [Path(__file__), *sorted((ROOT/'fixed_reward').glob('*.py')), ROOT/'module/rot.py',ROOT/'module/critic.py']},
              "notes": ["Rollouts use local simulator versions and new reset seeds, not original training transitions.",
                        "No raw expert NPZ required: obs z-scores use frozen demo statistics; they are not nearest-demo distances.",
                        "MC64 is an independent finite-sample sensitivity probe, not ground truth.",
                        "Clipping counterfactual changes the reward objective; positive scaling preserves trajectory ranking but changes optimizer numerics."],
              "rewards": {}}
    shared = {}
    shared_spec = None
    for state_path in sorted(args.root.glob('lane*/jobs/Hopper-v5/d4/s*/state.json')):
        state = json.loads(state_path.read_text())
        if state['status'] != 'completed':
            raise ValueError(f'Incomplete seed: {state_path}')
        for name,h in state['artifacts'].items():
            artifact = (args.root/name).resolve()
            if not artifact.is_relative_to(args.root.resolve()) or digest(artifact) != h:
                raise ValueError(f'Artifact hash mismatch: {name}')
        base=state_path.parent
        pre=base/'iq_pretrain/attempts'/Path(state['pretrain_output']).name/'last.pt'
        pp=base/'iq_ppo/attempts'/Path(state['rl_output']).name/'last.zip'
        payload,reward=load_reward(pre)
        model=PPO.load(pp, device='cpu')
        tag=f'iq_d4_s{state["seed"]}'
        datasets={'actor':rollout(reward.spec,direct_policy(reward),seeds),
                  'ppo':rollout(reward.spec,lambda obs:model.predict(obs,deterministic=True)[0],seeds)}
        if state['seed']==0:
            rng=np.random.default_rng(718)
            datasets['random']=rollout(reward.spec,lambda obs:rng.uniform(-1,1,len(reward.spec['action_low'])),seeds)
            datasets['zero']=rollout(reward.spec,lambda obs:np.zeros(len(reward.spec['action_low'])),seeds)
            shared=datasets
            shared_spec=reward.spec
        item={'checkpoint':str(pre),'sha256':digest(pre),'ppo_sha256':digest(pp),'data':payload['data'],
              'gamma':payload['gamma'],'temperature':payload['temperature'],'policies':{}}
        for name,data in datasets.items():
            scored=score(reward,data)
            np.savez_compressed(args.output/f'{tag}_{name}.npz',**data,**{f'diag_{k}':v for k,v in scored.items()})
            item['policies'][name]=summarize(data,scored,payload['gamma'])
            print(tag,name,{k:round(np.mean([e[k] for e in item['policies'][name]['episodes']]),3) for k in ('true_return','learned_return','discounted_learned_return')},flush=True)
        reward.assert_frozen()
        report['rewards'][tag]=item
        write(args.output/'audit.json',report)
    for index,cp in enumerate(args.bc_checkpoint):
        payload,reward=load_reward(cp)
        if payload['kind']!='bc':
            raise ValueError('Expected BC checkpoint')
        if shared and reward.spec != shared_spec:
            raise ValueError('Cannot cross-score trajectories from a different environment specification')
        tag=f'bc{index}_d{len(payload["data"]["episode_ids"])}'
        datasets={f'iq0_{k}':v for k,v in shared.items()}
        datasets['bc_actor']=rollout(reward.spec,direct_policy(reward),seeds)
        item={'checkpoint':str(cp),'sha256':digest(cp),'data':payload['data'],
              'method':payload.get('pretraining_method',{}),'gamma':payload['gamma'],'policies':{}}
        for name,data in datasets.items():
            scored=score(reward,data)
            np.savez_compressed(args.output/f'{tag}_{name}.npz',**data,**{f'diag_{k}':v for k,v in scored.items()})
            item['policies'][name]=summarize(data,scored,payload['gamma'])
            print(tag,name,{k:round(np.mean([e[k] for e in item['policies'][name]['episodes']]),3) for k in ('true_return','learned_return','discounted_learned_return')},flush=True)
        reward.assert_frozen()
        report['rewards'][tag]=item
        write(args.output/'audit.json',report)
    print('Saved',args.output,flush=True)


if __name__=='__main__':
    main()
