from copy import deepcopy
from dataclasses import asdict
import ast
import hashlib
import json
import math

import numpy as np
import pytest
from scipy.special import log_ndtr
import torch

from csil_reference import experiment as engine
from csil_reference import suite
from csil_reference.models import ActorSettings, ReferenceActor, tail_log_prob, AcmeSingleCritic
from csil_reference.learner import ReferenceLearner
from scripts import csil_experiment as legacy
from wrappers.fixed_bc_wrapper import environment_spec, make_bc_env, module_digest, assert_frozen


@pytest.fixture(autouse=True)
def legacy_isolation():
    torch.set_num_threads(1)
    before = {p: hashlib.sha256((engine.ROOT / p).read_bytes()).hexdigest() for p in legacy.SOURCES}
    yield
    assert before == {p: hashlib.sha256((engine.ROOT / p).read_bytes()).hexdigest() for p in legacy.SOURCES}
    assert legacy.FORMAT == 'copt-csil-bc-v2'


def actor(mode='acme_tail'):
    torch.manual_seed(81)
    a = ReferenceActor(ActorSettings(4, 2, hidden_sizes=(8, 8), bottleneck=3,
        stationary_features=8, density_mode=mode))
    a.set_observation_stats([1., 2., 3., 4.], [2., 1., .5, 3.])
    with torch.no_grad():
        a.mean_weights.normal_(std=.1)
    return a


@pytest.mark.parametrize('std', [.01, .3, 1.])
def test_boundary_density_matches_independent_scipy_tail_mass_and_is_finite(std):
    a = np.array([[-1., -.9999], [-.999, -.9], [.2, .8], [.999, .9999], [1., -1.]])
    mu = np.array([[.3, -.4]] * len(a)); ls = np.full_like(mu, np.log(std))
    cut = np.clip(a, -.999, .999); z = np.arctanh(cut)
    core = -.5 * (((z - mu) / std) ** 2 + 2 * ls + np.log(2 * np.pi)) - np.log1p(-cut ** 2)
    expected = np.where(cut <= -.999, log_ndtr((-np.arctanh(.999) - mu) / std) - np.log(.001),
        np.where(cut >= .999, log_ndtr((mu - np.arctanh(.999)) / std) - np.log(.001), core)).sum(-1, keepdims=True)
    tm, tl, ta = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in (mu, ls, a)]
    actual = tail_log_prob(tm, tl, ta)
    np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=2e-10, atol=2e-9)
    actual.mean().backward()
    assert torch.isfinite(tm.grad).all() and torch.isfinite(tl.grad).all()


def test_faithful_mean_gradient_does_not_depend_on_density_convention():
    a, b = actor('exact_tanh'), actor('acme_tail')
    obs = torch.randn(16, 4); action = torch.randn(16, 2).tanh(); action[::2, 0] = 1.
    a.supervised_loss(obs, action)[0].backward(); b.supervised_loss(obs, action)[0].backward()
    for (name, p), (_, q) in zip(a.named_parameters(), b.named_parameters()):
        if name != 'cholesky_raw':
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
        else:
            assert not torch.equal(p.grad, q.grad)


def test_sample_forward_and_scoring_share_density_and_freeze_guard():
    a = actor(); x = torch.randn(9, 4)
    sample, logp, _ = a.sample(x, torch.full((9, 2), 10.))
    torch.testing.assert_close(logp, a.log_prob(x, sample), rtol=0, atol=0)
    torch.testing.assert_close(logp, a(x).log_prob(sample), rtol=0, atol=0)
    from module.coherent import CoherentReward
    reward = CoherentReward(a); digest = module_digest(reward)
    from dataclasses import replace
    reward.actor.settings = replace(reward.actor.settings, density_mode='exact_tanh')
    with pytest.raises(RuntimeError, match='modified'):
        assert_frozen(reward, digest, reward.scale)


def test_replacement_sampler_has_full_batches_and_exact_resume():
    sampler = engine.ReplacementBatches(3, 32, 7)
    one = sampler.next(); state = sampler.state_dict(); two = sampler.next()
    restored = engine.ReplacementBatches(3, 32, 7); restored.load_state_dict(state)
    assert len(one) == 32 and len(one.unique()) <= 3
    torch.testing.assert_close(two, restored.next(), rtol=0, atol=0)


def test_optional_jax_gate_syntax_pins_and_missing_dependency_status(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import check_csil_reference_parity as gate
    for p in (engine.ROOT / 'csil_reference').rglob('*.py'):
        ast.parse(p.read_text(encoding='utf-8'))
    pins_dir = engine.ROOT / 'csil_reference/upstream'
    pins = json.loads((pins_dir / 'pins.json').read_text())
    for name, digest in pins['sha256'].items():
        assert hashlib.sha256((pins_dir / name).read_bytes()).hexdigest() == digest
    monkeypatch.setattr(gate.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout='["jax"]'))
    args = gate.parser().parse_args(['--output', str(tmp_path / 'missing'), '--check-only'])
    assert gate.run(args) == 2 and not args.output.exists()
    args.check_only, args.allow_missing_jax = False, True
    assert gate.run(args) == 0
    report = json.loads((args.output / 'parity_report.json').read_text())
    assert not report['parity_passed'] and report['status'] == 'not_run_missing_jax_dependencies'
    with pytest.raises(FileExistsError):
        gate.run(args)


@pytest.fixture(scope='module')
def inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp('ref_data')
    cfg = engine.configuration(['device=cpu', 'env.max_episode_steps=8'])
    env = make_bc_env(cfg); spec = environment_spec(cfg, env); episodes = []
    try:
        for ep in range(7):
            x, _ = env.reset(seed=80 + ep); rng = np.random.default_rng(ep)
            rows = {k: [] for k in ('obs', 'actions', 'next_obs', 'terminated', 'truncated', 'episode_id')}
            while True:
                action = rng.uniform(-1, 1, size=3).astype('float32'); action[0] = 1. if len(rows['obs']) % 2 else -1.
                following, _, term, trunc, _ = env.step(action)
                for k, v in dict(obs=x.copy(), actions=action, next_obs=following.copy(), terminated=[term], truncated=[trunc], episode_id=ep).items():
                    rows[k].append(v)
                x = following
                if term or trunc:
                    break
            episodes.append(rows)
    finally:
        env.close()
    paths = []
    for name, selected in [('train', episodes[:5]), ('holdout', episodes[5:])]:
        p = root / (name + '.npz')
        np.savez_compressed(p, **{k: np.concatenate([np.asarray(ep[k]) for ep in selected]) for k in selected[0]},
            metadata_json=json.dumps(dict(spec, quality='smoke_random', source_dataset='csil_reference_test_fixture')))
        paths.append(p)
    return paths


def options(inputs, output, *extra):
    args = ['--output', str(output), '--expert', str(inputs[0]), '--holdout', str(inputs[1]), '--seeds', '0',
        '--demo-counts', '5', '--device', 'cpu', '--threads', '1', '--allow-smoke']
    overrides = ['env.max_episode_steps=8', 'train.batch=8', 'agent.bc_feature_dim=6', 'agent.bc_hidden_dim=12',
        'csil.hidden_sizes=[8,8]', 'csil.bottleneck=3', 'csil.stationary_features=8', 'bc.updates=4',
        'bc.snapshots=[2,4]', 'bc.log_every=2', 'bc.checkpoint_every=2', 'eval.episodes=1', 'eval.interval=3',
        'rl.steps=6', 'rl.checkpoint_update=4', 'rl.replay_capacity=16', 'rl.learn_after=1', 'rl.critic_pretrain=2',
        'rl.critic_hidden_dim=8', 'rl.log_every=3', 'rl.checkpoint_every=3', 'rl.freeze_check_every=1']
    for x in overrides:
        args += ['--set', x]
    return suite.parser().parse_args(args + list(extra))


def test_read_only_preflight_control_matrix_and_legacy_defaults(inputs, tmp_path):
    args = options(inputs, tmp_path / 'preflight', '--check-only')
    plan = suite.run(args)
    assert not args.output.exists()
    assert plan['protocol']['family'] == engine.FAMILY
    assert plan['protocol']['source_updates'] == 4
    assert legacy.configuration().rl.checkpoint_update == 400
    base = engine.configuration()
    assert base.rl.checkpoint_update == 25000 and base.bc.learning_rate == .001
    cases = [suite.job_config(base, args, 5, 0, 'bc', c) for c in suite.BC_CASES]
    assert [c.bc.learning_rate for c in cases] == [.0003, .001, .001, .001]
    assert [c.bc.sampler for c in cases] == ['shuffle', 'shuffle', 'replacement', 'replacement']
    assert [c.reference.density_mode for c in cases] == ['exact_tanh'] * 3 + ['acme_tail']


def test_bc_resume_matches_continuous_and_boundary_changes_only_covariance(inputs, tmp_path):
    args = options(inputs, tmp_path / 'resumed', '--stop-after-bc', '2')
    assert len(suite.run(args)) == 4
    args.resume, args.stop_after_bc = True, None
    resumed = suite.run(args)
    fresh = options(inputs, tmp_path / 'fresh'); suite.run(fresh)
    assert len(resumed) == 8
    actors = {}
    for c in suite.BC_CASES:
        p = suite.path(args.output, 'bc', 5, c, 0) / 'bc_u4.pt'
        state, a, reward = engine.load_checkpoint(p)
        _, b, _ = engine.load_checkpoint(suite.path(fresh.output, 'bc', 5, c, 0) / 'bc_u4.pt')
        assert module_digest(a) == module_digest(b)
        assert state['bc_protocol']['learning_rate'] == suite.BC_CASES[c]['bc.learning_rate']
        assert state['training_stage'] == 'bc'
        assert state['actor_distribution']['density_mode'] == suite.BC_CASES[c]['reference.density_mode']
        actors[c] = a
        with pytest.raises(ValueError, match='Expected'):
            legacy.load_checkpoint(p)
    for (name, a), (_, b) in zip(actors['C2'].named_parameters(), actors['C3'].named_parameters()):
        if name != 'cholesky_raw':
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        else:
            assert not torch.equal(a, b)
    assert len(suite.run(args)) == 8


def test_all_requires_completed_source_budget_before_writing(inputs, tmp_path):
    args = options(inputs, tmp_path / 'bad', '--phase', 'all', '--stop-after-bc', '2')
    with pytest.raises(ValueError, match='source budget'):
        suite.run(args)
    assert not args.output.exists()


def test_all_rl_arms_keep_shared_bc_and_only_refine_requested_reward(inputs, tmp_path):
    args = options(inputs, tmp_path / 'all', '--phase', 'all', '--bc-cases', 'C3')
    rows = suite.run(args)
    assert len([r for r in rows if r['phase'] == 'rl']) == 9
    sources = set()
    for case in suite.RL_CASES:
        folder = suite.path(args.output, 'rl', 5, case, 0)
        info = json.loads((folder / 'summary.json').read_text()); protocol = json.loads((folder / 'protocol.json').read_text())
        assert info['reference_unchanged']
        assert (info['initial_reward_digest'] != info['final_reward_digest']) == (case == 'refine_aligned')
        assert (protocol['initialization']['online_critic_optimizer_states'] == 0) == (case != 'fixed_copt')
        sources.add(info['bc_source_sha256'])
        assert protocol['initialization']['bc_updates'] == 4
        assert 'startup' in info['rows'][-1]['episodes'][0]
        engine.load_checkpoint(folder / 'reward.pt')
    assert len(sources) == 1
    args.resume = True; assert len(suite.run(args)) == len(rows)
    (suite.path(args.output, 'rl', 5, 'fixed_aligned', 0) / 'policy.pt').write_bytes(b'tamper')
    with pytest.raises(ValueError, match='changed'):
        suite.run(args)


def test_rl_resume_and_config_mismatch(inputs, tmp_path):
    args = options(inputs, tmp_path / 'rl_resume', '--phase', 'all', '--bc-cases', 'C3',
                   '--rl-cases', 'fixed_aligned', '--stop-after-rl', '3')
    suite.run(args)
    args.phase, args.resume, args.stop_after_rl = 'rl', True, None
    suite.run(args)
    state = torch.load(suite.path(args.output, 'rl', 5, 'fixed_aligned', 0) / 'last.pt', weights_only=False)
    assert state['step'] == 6 and state['replay']['size'] == 6 and state['resumes'] == 1
    args.overrides += ['rl.beta_ratio=.2']
    with pytest.raises(ValueError, match='changed'):
        suite.run(args)


def test_checkpoint_density_or_stage_tampering_is_rejected(inputs, tmp_path):
    args = options(inputs, tmp_path / 'saved', '--bc-cases', 'C3'); suite.run(args)
    p = suite.path(args.output, 'bc', 5, 'C3', 0) / 'bc_u4.pt'
    state = torch.load(p, weights_only=True); state['actor_architecture']['boundary_threshold'] = .99
    torch.save(state, p)
    with pytest.raises(ValueError, match='metadata'):
        engine.load_checkpoint(p)


def learner_cfg(**extra):
    cfg = engine.configuration(['device=cpu']); cfg.seed = 2
    values = engine.learner_config(cfg)
    values.update(critic_hidden_dim=8, freeze_check_every=1, **extra)
    return values


def test_reference_critic_structure_temperature_and_target_bound(monkeypatch):
    learner = ReferenceLearner(actor(), learner_cfg())
    assert isinstance(learner.critic, AcmeSingleCritic)
    assert isinstance(learner.critic.network[2], torch.nn.Tanh)
    assert isinstance(learner.critic.network[4], torch.nn.ELU)
    assert learner.beta_raw == pytest.approx(.03 / 2)
    batch = dict(obs=torch.randn(4, 4), next_obs=torch.randn(4, 4), actions=torch.zeros(4, 2),
                 terminated=torch.tensor([[0.], [1.], [0.], [0.]]), truncated=torch.ones(4, 1))
    monkeypatch.setattr(learner, 'q', lambda net, obs, actions, **kw: torch.full((len(obs), 1), 1e8))
    target = learner.target_values(batch)
    expected = learner.reward(batch['obs'], batch['actions']).detach()
    torch.testing.assert_close(target[1], expected[1])
    torch.testing.assert_close(target[0], expected[0] + .99 * learner.future_bound)
    assert float(target[2]) > float(expected[2])  # truncation still bootstraps
