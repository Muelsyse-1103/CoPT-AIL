from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import csil_experiment as engine
from scripts import run_csil_ablation as suite
from wrappers.fixed_bc_wrapper import environment_spec, make_bc_env, module_digest


@pytest.fixture(scope='module')
def inputs(tmp_path_factory):
    torch.set_num_threads(1)
    root = tmp_path_factory.mktemp('csil_data')
    cfg = engine.configuration(['env.max_episode_steps=8', 'device=cpu'])
    env = make_bc_env(cfg)
    spec = environment_spec(cfg, env)
    episodes = []
    try:
        for ep in range(7):
            obs, _ = env.reset(seed=80 + ep)
            rows = {k: [] for k in ('obs', 'actions', 'next_obs', 'terminated', 'truncated', 'episode_id')}
            rng = np.random.default_rng(ep)
            while True:
                action = rng.uniform(-.5, .5, size=3).astype('float32')
                following, _, term, trunc, _ = env.step(action)
                for k, v in dict(obs=obs.copy(), actions=action, next_obs=following.copy(),
                                 terminated=[term], truncated=[trunc], episode_id=ep).items():
                    rows[k].append(v)
                obs = following
                if term or trunc:
                    break
            episodes.append(rows)
    finally:
        env.close()
    metadata = dict(spec, quality='smoke_random', source_dataset='explicit_csil_test_fixture')
    paths = []
    for name, selected in [('train', episodes[:5]), ('holdout', episodes[5:])]:
        path = root / (name + '.npz')
        np.savez_compressed(path, **{k: np.concatenate([np.asarray(ep[k]) for ep in selected]) for k in selected[0]},
                            metadata_json=json.dumps(metadata))
        paths.append(path)
    return paths


def args(inputs, output, *extra):
    values = ['--output', str(output), '--expert', str(inputs[0]), '--holdout', str(inputs[1]),
        '--seeds', '0', '--demo-counts', '5', '--threads', '1', '--device', 'cpu', '--allow-smoke']
    overrides = ['env.max_episode_steps=8', 'train.batch=8', 'agent.bc_feature_dim=6', 'agent.bc_hidden_dim=12',
        'csil.hidden_sizes=[8,8]', 'csil.bottleneck=3', 'csil.stationary_features=8', 'bc.updates=4',
        'bc.snapshots=[2,4]', 'bc.log_every=2', 'bc.checkpoint_every=2', 'bc.min_updates=0',
        'eval.episodes=1', 'eval.interval=3', 'rl.steps=6', 'rl.checkpoint_update=2', 'rl.batch_size=8',
        'rl.replay_capacity=16', 'rl.learn_after=1', 'rl.critic_pretrain=2', 'rl.critic_hidden_dim=8',
        'rl.log_every=3', 'rl.checkpoint_every=3', 'rl.freeze_check_every=1']
    for override in overrides:
        values += ['--set', override]
    return suite.parser().parse_args(values + list(extra))


def test_preflight_is_read_only_and_invalid_overlap_fails(inputs, tmp_path):
    options = args(inputs, tmp_path / 'check', '--check-only')
    plan = suite.run(options)
    assert not options.output.exists()
    assert plan['protocol']['bc_matrix']['D4']['csil.activation'] == 'triangle'
    options.holdout = options.expert
    with pytest.raises(ValueError, match='overlap'):
        suite.run(options)
    assert not options.output.exists()


def test_standalone_rejects_ambiguous_stopping_budget_before_work(tmp_path):
    import train_fixed_csil as entry
    options = entry.parser().parse_args(['--output', str(tmp_path / 'no_work'), '--stop-after', '32'])
    with pytest.raises(ValueError, match='requires --stage'):
        entry.run(options)
    assert not options.output.exists()


def test_bc_all_conditions_exact_resume_and_calibration_invariance(inputs, tmp_path):
    options = args(inputs, tmp_path / 'resume', '--stop-after-bc', '2')
    first = suite.run(options)
    assert len(first) == 7
    options.resume, options.stop_after_bc = True, None
    resumed = suite.run(options)
    assert len(resumed) == 14
    fresh = args(inputs, tmp_path / 'fresh')
    continuous = suite.run(fresh)
    for condition in suite.BC_CONDITIONS:
        for budget in (2, 4):
            left = suite.job_path(options.output, 'bc', 5, condition, 0) / f'bc_u{budget}.pt'
            right = suite.job_path(fresh.output, 'bc', 5, condition, 0) / f'bc_u{budget}.pt'
            _, a, _ = engine.load_checkpoint(left)
            _, b, _ = engine.load_checkpoint(right)
            assert module_digest(a) == module_digest(b)
    _, original, _ = engine.load_checkpoint(suite.job_path(options.output, 'bc', 5, 'D0', 0) / 'bc_u2.pt')
    _, calibrated, _ = engine.load_checkpoint(suite.job_path(options.output, 'bc', 5, 'D6', 0) / 'bc_u4.pt')
    batch = torch.randn(17, 11)
    torch.testing.assert_close(original.deterministic(batch), calibrated.deterministic(batch), rtol=0, atol=0)
    assert len(suite.run(options)) == 14  # verified completed outputs are skipped


def test_entropy_stop_is_effective_and_actual_budget_is_reported(inputs, tmp_path):
    options = args(inputs, tmp_path / 'stop', '--bc-conditions', 'D4', '--set', 'bc.entropy_floor=100',
                   '--set', 'bc.entropy_patience=1')
    rows = suite.run(options)
    assert len(rows) == 2
    assert {r['actual_updates'] for r in rows} == {1}
    assert all(r['stopped'] for r in rows)
    state, _, _ = engine.load_checkpoint(options.output / 'bc/d5/D4/s0/bc_u4.pt')
    assert state['pretraining']['requested_updates'] == 4
    assert state['pretraining']['updates'] == 1


def test_all_rl_ablations_on_real_mujoco_and_completed_tamper_rejected(inputs, tmp_path):
    options = args(inputs, tmp_path / 'all', '--phase', 'all', '--bc-conditions', 'D4',
                   '--rl-conditions', *suite.RL_CONDITIONS)
    rows = suite.run(options)
    assert len([r for r in rows if r['phase'] == 'rl']) == 3 * len(suite.RL_CONDITIONS)
    for condition in suite.RL_CONDITIONS:
        folder = suite.job_path(options.output, 'rl', 5, condition, 0)
        summary = json.loads((folder / 'summary.json').read_text())
        assert summary['reference_unchanged']
        changed = summary['initial_reward_digest'] != summary['final_reward_digest']
        assert changed == (condition == 'R7_online_reward')
        protocol = json.loads((folder / 'protocol.json').read_text())
        assert protocol['initialization']['beta_actual'] > 0
        if condition != 'R1_no_init':
            assert abs(protocol['initialization']['initial_kl']) < 1e-5
    options.resume = True
    assert len(suite.run(options)) == len(rows)
    (options.output / 'rl/d5/R0/s0/policy.pt').write_bytes(b'tamper')
    with pytest.raises(ValueError, match='changed'):
        suite.run(options)


def test_rl_restart_resume_restores_replay_and_finishes(inputs, tmp_path):
    options = args(inputs, tmp_path / 'rl_resume', '--phase', 'all', '--bc-conditions', 'D4',
                   '--rl-conditions', 'R0', '--stop-after-rl', '3')
    suite.run(options)
    options.phase, options.resume, options.stop_after_rl = 'rl', True, None
    suite.run(options)
    path = options.output / 'rl/d5/R0/s0/last.pt'
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert state['step'] == 6
    assert state['replay']['size'] == 6
    assert state['resumes'] == 1
    assert state['learner']['updates'] == 6


def test_corrupt_contract_and_changed_resume_settings_rejected(inputs, tmp_path):
    options = args(inputs, tmp_path / 'mismatch', '--bc-conditions', 'D4')
    suite.run(options)
    options.resume = True
    options.overrides += ['rl.beta_ratio=.2']
    with pytest.raises(ValueError, match='changed'):
        suite.run(options)
