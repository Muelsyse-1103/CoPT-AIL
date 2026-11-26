import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gymnasium as gym
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from dataset.bc_dataset import load_bc_dataset
from module.rot import ActorStd
from scripts.reset_cliff_fixed_bc import (expected_next, pretrain_bc, q_learning,
    recover_and_solve, tie_aware_probability)
from train_fixed_bc import FORMAT, load_bc, new_bc, run
from wrappers.fixed_bc_wrapper import (FixedBCRewardWrapper, UnitActions, assert_frozen,
    freeze_bc_reward, module_digest)


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(2)


def test_native_reward_is_exact_co_pt_density_and_independent_copy():
    actor = ActorStd(3, 2, 4, 8)
    actor.eval()
    reward = freeze_bc_reward(actor)
    x, a = torch.randn(7, 3), torch.rand(7, 2) * 2 - 1
    expected = actor.log_prob(x, a).detach() / 2
    digest = module_digest(reward)
    torch.testing.assert_close(reward(x, a), expected, rtol=0, atol=0)
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.add_(1.)
    torch.testing.assert_close(reward(x, a), expected, rtol=0, atol=0)
    assert_frozen(reward, digest, .5)
    reward.log_std_bounds = (-3, 2)
    with pytest.raises(RuntimeError, match='modified'):
        assert_frozen(reward, digest, .5)


class ProbeEnv(gym.Env):
    observation_space = gym.spaces.Box(-100., 100., (3,), dtype=np.float32)
    action_space = gym.spaces.Box(-3., 5., (2,), dtype=np.float32)

    def __init__(self, terminate=False, true_reward=123.):
        self.terminate, self.true_reward = terminate, true_reward

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return np.array([1., 2., 3.], dtype=np.float32), {}

    def step(self, action):
        self.executed = action
        return np.array([4., 5., 6.], dtype=np.float32), self.true_reward, self.terminate, not self.terminate, {}


@pytest.mark.parametrize('terminate', [False, True])
def test_wrapper_uses_pretransition_obs_executed_action_and_preserves_boundary(terminate):
    reward = freeze_bc_reward(ActorStd(3, 2, 4, 8))
    base = ProbeEnv(terminate)
    env = FixedBCRewardWrapper(UnitActions(base), reward)
    initial, _ = env.reset()
    action = np.array([2., -2.], dtype=np.float32)
    with torch.no_grad():
        expected = reward(torch.tensor(initial)[None], torch.tensor([[1., -1.]])).item()
    _, actual, term, trunc, info = env.step(action)
    assert (term, trunc) == (terminate, not terminate)
    np.testing.assert_array_equal(base.executed, [5., -3.])
    assert actual == expected and info['true_reward'] == 123.
    base.true_reward = -1e9
    env.reset()
    assert env.step(action)[1] == actual
    with pytest.raises(RuntimeError, match='reset'):
        env.step(action)


def test_one_complete_trajectory_and_raw_observations(tmp_path):
    spec = {'env_id': 'probe', 'env_kwargs': {}, 'max_episode_steps': 2,
            'obs_dim': 1, 'action_low': [-3.], 'action_high': [5.]}
    arrays = {'obs': np.array([[1.], [2.], [11.], [12.]]),
              'next_obs': np.array([[2.], [3.], [12.], [13.]]),
              'actions': np.array([[-3.], [5.], [-3.], [5.]]),
              'episode_id': np.array([0, 0, 1, 1]), 'terminated': np.zeros((4, 1)),
              'truncated': np.array([[0], [1], [0], [1]])}
    path = tmp_path / 'data.npz'
    np.savez(path, **arrays, metadata_json=json.dumps(dict(spec, quality='smoke_random')))
    with pytest.raises(ValueError, match='not expert'):
        load_bc_dataset(path, spec)
    data, provenance = load_bc_dataset(path, spec, allow_smoke=True)
    assert len(data) == 2 and len(provenance['episode_ids']) == 1
    np.testing.assert_array_equal(data.tensors[0].numpy() % 10, [[1.], [2.]])
    np.testing.assert_array_equal(data.tensors[1], [[-1.], [1.]])
    with pytest.raises(ValueError, match='environment mismatch'):
        load_bc_dataset(path, dict(spec, env_id='different'), allow_smoke=True)
    arrays['truncated'][1] = 0
    np.savez(path, **arrays, metadata_json=json.dumps(spec))
    with pytest.raises(ValueError, match='complete'):
        load_bc_dataset(path, spec)


def test_all_five_envs_compose_and_nonsoft_contract_rejects_entropy(tmp_path):
    for name in ('ant', 'halfcheetah', 'hopper', 'walker2d', 'swimmer'):
        with initialize_config_dir(version_base='1.3', config_dir=str(ROOT / 'conf')):
            cfg = compose(config_name='fixed_bc', overrides=[f'env={name}'])
        assert cfg.expert.demos == 1 and cfg.bc.epochs == 2 and cfg.ppo.ent_coef == 0
    cfg.ppo.ent_coef = .01
    with pytest.raises(ValueError, match='non-soft PPO'):
        run(cfg)


@pytest.mark.parametrize('horizon', [1, 2, 6])
def test_two_epochs_soft_recovery_delta_and_terminal_ties(horizon):
    rho = np.full(8, 1 / 8)
    q, seen, _, trace = pretrain_bc(horizon, rho, epochs=2)
    assert trace[1]['nll'] < trace[0]['nll']
    solution = recover_and_solve(q, rho)
    np.testing.assert_allclose(solution['soft_q'], q, atol=1e-12)
    advantage = solution['delta'][:-1, :-1] - solution['delta'][:-1, -1, None]
    assert advantage.min() >= -1e-12
    gap = solution['hard_q'][:, :-1, 0] - solution['hard_q'][:, :-1, 1]
    assert np.all(gap[:-1] > 0)
    assert np.all(gap[-1, ~seen[-1]] == 0)
    assert np.all(tie_aware_probability(solution['hard_q'][-1, :-1])[~seen[-1]] == .5)


def test_sampled_q_learning_recovers_unseen_nonfinal_actions():
    rho = np.full(8, 1 / 8)
    q, seen, *_ = pretrain_bc(6, rho)
    result = recover_and_solve(q, rho)
    learned = q_learning(result['reward'], rho, sweeps=12000)
    gap = learned[:, :-1, 0] - learned[:, :-1, 1]
    assert np.all(gap[:-1][~seen[:-1]] > 0)
    np.testing.assert_allclose(gap[-1, ~seen[-1]], 0)
    assert np.abs(learned - result['hard_q']).max() < .015


def test_hard_dp_agrees_with_exhaustive_policy_search():
    rho = np.array([.3, .7])
    q, *_ = pretrain_bc(3, rho)
    solution = recover_and_solve(q, rho)
    best = np.full((4, 3), -np.inf)
    for choices in itertools.product(range(2), repeat=9):
        policy = np.array(choices).reshape(3, 3)
        value = np.zeros((4, 3))
        for h in reversed(range(3)):
            candidate = solution['reward'][h] + expected_next(value[h + 1], rho)
            value[h] = candidate[np.arange(3), policy[h]]
        best = np.maximum(best, value)
    np.testing.assert_allclose(solution['hard_v'], best, atol=1e-12)


def test_bounds_alone_are_insufficient_and_immediate_unseen_rewards_can_reverse():
    q = np.zeros((2, 3, 2))
    q[:, 0, 0] = 2
    q[:, 1, 1] = 2
    result = recover_and_solve(q, np.array([.5, .5]))
    assert result['hard_q'][0, 1, 0] < result['hard_q'][0, 1, 1]
    q, seen, *_ = pretrain_bc(6, np.full(8, 1 / 8))
    result = recover_and_solve(q, np.full(8, 1 / 8))
    gap = result['reward'][:, :-1, 0] - result['reward'][:, :-1, 1]
    assert np.all(gap[:-1][~seen[:-1]] < 0)


def test_future_support_mass_and_state_potential_boundary():
    q = np.zeros((2, 3, 2))
    q[:, 0, 0] = 2
    no_mass = recover_and_solve(q, np.array([0., 1.]))
    assert no_mass['hard_q'][0, 1, 0] == no_mass['hard_q'][0, 1, 1]
    rho = np.array([.5, .5])
    result = recover_and_solve(q, rho)
    potential = np.random.default_rng(11).normal(size=(2, 3, 1))
    shifted = recover_and_solve(q + potential, rho)
    np.testing.assert_allclose(shifted['hard_q'][:, :, 0] - shifted['hard_q'][:, :, 1],
        result['hard_q'][:, :, 0] - result['hard_q'][:, :, 1], atol=1e-12)
    assert not np.allclose(result['reward'], shifted['reward'])


def test_new_pipeline_has_no_legacy_dependency():
    import ast
    for relative in ('train_fixed_bc.py', 'dataset/bc_dataset.py', 'wrappers/fixed_bc_wrapper.py'):
        tree = ast.parse((ROOT / relative).read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or '').startswith('fixed_reward')
            if isinstance(node, ast.Import):
                assert all(not alias.name.startswith('fixed_reward') for alias in node.names)


def test_checkpoint_identity_and_retired_format_rejection(tmp_path):
    with initialize_config_dir(version_base='1.3', config_dir=str(ROOT / 'conf')):
        cfg = compose(config_name='fixed_bc', overrides=['device=cpu'])
    spec = {'env_id': 'Probe-v0', 'obs_dim': 3, 'action_low': [-1., -1.], 'action_high': [1., 1.]}
    agent = new_bc(cfg, spec)
    state = {'format': FORMAT, 'actor': agent.actor.state_dict(), 'spec': spec,
             'reward_scale': .5, 'log_std_bounds': [-5, 2],
             'pretraining': {'actor_after': module_digest(agent.actor), 'provenance': {'quality': 'test'}}}
    cfg.checkpoint = str(tmp_path / 'bc.pt')
    torch.save(state, cfg.checkpoint)
    loaded, _ = load_bc(cfg, spec)
    assert module_digest(loaded.actor) == module_digest(agent.actor)
    with pytest.raises(ValueError, match='environment'):
        load_bc(cfg, dict(spec, env_id='Other-v0'))
    cfg.reward.per_action_dim = False
    with pytest.raises(ValueError, match='scale'):
        load_bc(cfg, spec)
    cfg.reward.per_action_dim = True
    state['pretraining']['actor_after'] = 'wrong'
    torch.save(state, cfg.checkpoint)
    with pytest.raises(ValueError, match='digest'):
        load_bc(cfg, spec)
    torch.save({'format_version': 1, 'kind': 'bc'}, cfg.checkpoint)
    with pytest.raises(ValueError, match='retired'):
        load_bc(cfg, spec)
