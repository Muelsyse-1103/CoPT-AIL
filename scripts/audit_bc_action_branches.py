"""Paired MuJoCo action interventions with frozen policies and rewards.

Changes the first action only within each continuation group. Full integration
state, RNG and episode clock are restored before every branch. No training.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import sys

import gymnasium as gym
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fixed_reward.rewards import BCRelativeReward, module_digest
from scripts.audit_reward_transfer import digest, direct_policy, load_reward, write

BC = ROOT/'runs/bc_grid_v1/lane1/jobs/bc_fixedstd_sigma0.1_d1_s0/attempts/0001/last.pt'
RUNS = ROOT/'runs/bc_d1_density_probe_v1'
STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


def snapshot(env):
    u = env.unwrapped
    state = np.empty(mujoco.mj_stateSize(u.model, STATE_SPEC))
    mujoco.mj_getState(u.model, u.data, state, STATE_SPEC)
    return {'integration': state, 'elapsed_steps': int(env._elapsed_steps),
            'rng': deepcopy(u.np_random.bit_generator.state), 'obs': u._get_obs().copy()}


def restore(env, saved):
    u = env.unwrapped
    mujoco.mj_resetData(u.model, u.data)
    mujoco.mj_setState(u.model, u.data, saved['integration'], STATE_SPEC)
    mujoco.mj_forward(u.model, u.data)
    # mj_forward can modify the solver warmstart; restore integration inputs.
    mujoco.mj_setState(u.model, u.data, saved['integration'], STATE_SPEC)
    env._elapsed_steps = saved['elapsed_steps']
    u.np_random.bit_generator.state = deepcopy(saved['rng'])
    obs = u._get_obs().copy()
    np.testing.assert_array_equal(obs, saved['obs'])
    return obs


def check_restore(env):
    obs, _ = env.reset(seed=81321)
    rng = np.random.default_rng(141)
    for _ in range(3):
        obs, _, terminal, truncated, _ = env.step(rng.uniform(-.2, .2, 3).astype(np.float32))
        assert not (terminal or truncated)
    saved = snapshot(env)
    action = np.array([.2, -.3, .1], dtype=np.float32)
    expected = env.step(action)
    expected_state = snapshot(env)
    # Disturb both physics and episode clock before restoration.
    env.reset(seed=42)
    env.step(np.ones(3, dtype=np.float32))
    restore(env, saved)
    actual = env.step(action)
    np.testing.assert_array_equal(actual[0], expected[0])
    assert actual[1:4] == expected[1:4]
    np.testing.assert_array_equal(snapshot(env)['integration'], expected_state['integration'])
    assert env._elapsed_steps == expected_state['elapsed_steps']
    return {'observation_max_error': 0., 'integration_max_error': 0.,
            'reward_equal': True, 'terminal_and_clock_equal': True}


@torch.no_grad()
def model_action(model, obs, noise=None):
    x = torch.as_tensor(obs, dtype=torch.float32)[None]
    dist = model.policy.get_distribution(x).distribution
    action = dist.loc[0]
    if noise is not None:
        action = action + dist.scale[0]*torch.as_tensor(noise, dtype=torch.float32)
    return action.numpy().clip(-1, 1).astype(np.float32)


@torch.no_grad()
def critic(model, obs):
    return float(model.policy.predict_values(torch.as_tensor(obs, dtype=torch.float32)[None]).item())


@torch.no_grad()
def bc_neighborhood_probability(model, obs, bc_action, radius):
    dist = model.policy.get_distribution(torch.as_tensor(obs, dtype=torch.float32)[None]).distribution
    lo = np.asarray(bc_action, np.float64)-radius
    hi = np.asarray(bc_action, np.float64)+radius
    lo[lo <= -1.] = -np.inf
    hi[hi >= 1.] = np.inf
    mean, std = dist.loc[0].double(), dist.scale[0].double()
    probability = torch.special.ndtr((torch.as_tensor(hi)-mean)/std)-torch.special.ndtr((torch.as_tensor(lo)-mean)/std)
    return float(probability.prod())


@torch.no_grad()
def load_inputs():
    _, raw = load_reward(BC)
    rewards, models, sources = {}, {}, {str(BC.relative_to(ROOT)): digest(BC)}
    for tag in ('sigma0.1', 'sigma0.3'):
        directory = RUNS/tag/'s0'
        manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
        assert manifest['reward_provenance']['sha256'] == digest(BC)
        saved = torch.load(directory/'frozen_reward.pt', map_location='cpu', weights_only=True)
        meta = saved['signature']['reward_semantics']
        reward = BCRelativeReward(raw.actor, raw.transform, raw.spec, 'C1',
                                  density_std=meta['density_calibration']['std'], scale=meta['scale'])
        reward.load_state_dict(saved['state_dict'], strict=True)
        reward.seal()
        assert module_digest(reward) == manifest['reward_digest_after']
        model = PPO.load(directory/'last.zip', device='cpu')
        assert module_digest(model.policy) == manifest['policy_final_digest']
        assert model._n_updates == 80 and model.gamma == .99
        rewards[tag], models[tag] = reward, model
        for name in ('manifest.json', 'last.zip', 'frozen_reward.pt'):
            p = directory/name
            sources[str(p.relative_to(ROOT))] = digest(p)
    return raw, rewards, models, sources


def collect_anchors(env, seeds, bc, model):
    anchors = []
    for seed in seeds:
        for source, times, predict in [('reset', [0], bc), ('bc', [30, 100], bc),
                                      ('ppo', [2, 4, 6], lambda o: model_action(model, o))]:
            obs, _ = env.reset(seed=seed)
            for t in range(max(times)+1):
                if t in times:
                    anchors.append({'id': len(anchors), 'seed': seed, 'source': source,
                                    'source_t': t, 'state': snapshot(env)})
                if t == max(times):
                    break
                obs, _, term, trunc, _ = env.step(predict(obs))
                if term or trunc:
                    raise RuntimeError(f'Anchor {source} seed {seed} terminated at {t+1}')
    return anchors


def actions_at(obs, bc, models, radius):
    base = np.asarray(bc(obs), dtype=np.float32)
    actions = {'bc': base, 'ppo_wide': model_action(models['sigma0.3'], obs),
               'ppo_control': model_action(models['sigma0.1'], obs), 'zero': np.zeros(3, dtype=np.float32)}
    for dim in range(3):
        for sign in (-1, 1):
            changed = base.copy()
            changed[dim] += sign*radius
            actions[f'bc_d{dim}_{"minus" if sign < 0 else "plus"}'] = changed.clip(-1, 1)
    return actions


def trajectory(env, state, first, predict, horizon):
    obs = restore(env, state)
    records = {k: [] for k in ('obs', 'actions', 'next_obs', 'true_reward', 'terminated', 'truncated', 'x')}
    for t in range(horizon):
        action = first if t == 0 else predict(obs, t)
        nxt, reward, term, trunc, info = env.step(action)
        for key, value in zip(records, (obs.copy(), action.copy(), nxt.copy(), reward, term, trunc, info['x_position'])):
            records[key].append(value)
        obs = nxt
        if term or trunc:
            break
    return {k: np.asarray(v) for k, v in records.items()}


@torch.no_grad()
def score_trajectory(data, rewards, models, horizon):
    result = {'length': len(data['obs']), 'terminated': bool(data['terminated'][-1]),
              'truncated': bool(data['truncated'][-1]),
              'survived_horizon': len(data['obs']) == horizon and not bool(data['terminated'][-1]),
              'true_return': float(data['true_reward'].sum()), 'scores': {}}
    for tag, reward in rewards.items():
        pieces = []
        for begin in range(0, len(data['obs']), 256):
            sl = slice(begin, begin+256)
            values = reward.diagnostics(data['obs'][sl], data['actions'][sl])['relative_reward_unscaled']
            pieces.append(values.flatten().numpy().astype(np.float64)*reward.scale)
        r = np.concatenate(pieces)
        v0, v1 = critic(models[tag], data['obs'][0]), critic(models[tag], data['next_obs'][0])
        boot = float(r[0]+.99*(not bool(data['terminated'][0]))*v1)
        result['scores'][tag] = {'first_reward': float(r[0]), 'critic_v0': v0,
                                'one_step_bootstrap_q': boot, 'one_step_td_advantage': boot-v0,
                                'discounted_return': float(r @ (.99**np.arange(len(r)))),
                                'positive_reward_fraction': float((r > 0).mean()),
                                'prefix_discounted_returns': {str(h): float(r[:h] @ (.99**np.arange(min(h, len(r)))))
                                                               for h in sorted({1, 20, 100, horizon}) if h <= horizon}}
        data[f'reward_{tag}'] = r
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--horizon', type=int, default=200)
    parser.add_argument('--stochastic-repeats', type=int, default=16)
    parser.add_argument('--radius', type=float, default=.1)
    args = parser.parse_args()
    if not (1 <= args.seeds <= 10 and 20 <= args.horizon <= 500 and args.stochastic_repeats >= 0 and 0 < args.radius <= .3):
        parser.error('Require seeds 1..10, horizon 20..500, nonnegative repetitions, radius (0,.3].')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    raw, rewards, models, sources = load_inputs()
    for p in (Path(__file__), ROOT/'scripts/audit_reward_transfer.py', *sorted((ROOT/'fixed_reward').glob('*.py')), ROOT/'module/rot.py'):
        sources[str(p.relative_to(ROOT))] = digest(p)
    before = {tag: module_digest(model.policy) for tag, model in models.items()}
    seeds = list(range(81000, 81000+args.seeds))
    contract = {'created_utc': datetime.now(timezone.utc).isoformat(), 'seeds': seeds, 'horizon': args.horizon,
                'radius': args.radius, 'stochastic_repeats': args.stochastic_repeats,
                'anchor_plan': {'reset': [0], 'bc': [30, 100], 'ppo': [2, 4, 6]},
                'state_spec': int(STATE_SPEC), 'input_hashes': sources,
                'discount': .99, 'horizon_bootstrap': False, 'analysis_optimizer_updates': 0,
                'recovery_definition': 'Survival to horizon under BC continuation; not a proof of full episode recovery.',
                'stochastic_noise': 'Independent seed per anchor/repetition; shared Gaussian draws across first actions.',
                'versions': {k: importlib.metadata.version(k) for k in ('torch','gymnasium','mujoco','stable-baselines3','numpy')}}
    write(args.output/'contract.json', contract)
    env = gym.make(raw.spec['env_id'], max_episode_steps=raw.spec['max_episode_steps'], **raw.spec['env_kwargs'])
    bc = direct_policy(raw)
    records, arrays, anchor_meta = [], {}, []
    try:
        restore_check = check_restore(env)
        anchors = collect_anchors(env, seeds, bc, models['sigma0.3'])
        for anchor in anchors:
            state = anchor['state']
            acts = actions_at(state['obs'], bc, models, args.radius)
            meta = {k: v for k, v in anchor.items() if k != 'state'}
            meta.update(elapsed_steps=state['elapsed_steps'], rng=state['rng'],
                        bc_neighborhood_probability={tag: bc_neighborhood_probability(model, state['obs'], acts['bc'], args.radius)
                                                     for tag, model in models.items()})
            anchor_meta.append(meta)
            arrays[f'anchor{anchor["id"]}_integration'] = state['integration']
            arrays[f'anchor{anchor["id"]}_obs'] = state['obs']
            branches = [('bc', 0, lambda o, t: bc(o)),
                        ('ppo_deterministic', 0, lambda o, t: model_action(models['sigma0.3'], o))]
            if anchor['source'] == 'reset':
                for repeat in range(args.stochastic_repeats):
                    noise = np.random.default_rng(991000+anchor['seed']*100+repeat).standard_normal((args.horizon, 3))
                    arrays[f'anchor{anchor["id"]}_noise{repeat}'] = noise
                    branches.append(('ppo_stochastic', repeat,
                                     lambda o, t, noise=noise: model_action(models['sigma0.3'], o, noise[t])))
            for continuation, repeat, predictor in branches:
                for name, action in acts.items():
                    if continuation == 'ppo_stochastic' and name not in ('bc', 'ppo_wide', 'zero'):
                        continue
                    data = trajectory(env, state, action, predictor, args.horizon)
                    row = {'id': len(records), 'anchor': anchor['id'], 'first_action': name,
                           'continuation': continuation, 'repetition': repeat, 'action': action.tolist(),
                           **score_trajectory(data, rewards, models, args.horizon)}
                    records.append(row)
                    for key, values in data.items():
                        arrays[f'branch{row["id"]}_{key}'] = values
            print(f'anchor {anchor["id"]+1}/{len(anchors)} {anchor["source"]}@{anchor["source_t"]}: {len(records)} branches', flush=True)
    finally:
        env.close()
    for tag, model in models.items():
        assert before[tag] == module_digest(model.policy) and model._n_updates == 80
        rewards[tag].assert_frozen()
    for name, expected in sources.items():
        assert digest(ROOT/name) == expected, name
    np.savez_compressed(args.output/'trajectories.npz', **arrays)
    write(args.output/'results.json', {'contract': contract, 'anchors': anchor_meta, 'branches': records,
                                     'state_restore_check': restore_check, 'checks_passed': True,
                                     'trajectories_sha256': digest(args.output/'trajectories.npz')})
    print(f'Complete: {len(anchors)} anchors, {len(records)} branches; no optimizer updates.', flush=True)


if __name__ == '__main__':
    main()
