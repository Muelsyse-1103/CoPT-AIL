from copy import deepcopy
from dataclasses import asdict
import json

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from agent.coherent import CoherentLearner, Replay, mixed_batch
from module.coherent import CoherentActor, CoherentReward, DensityConfig, gaussian_kl
from module.rot import ActorStd
from scripts import csil_experiment as engine
from scripts.evaluate_bc_reward_correlation import load_native_reward
from scripts.evaluate_bc_reward_generalization import predict_scores
from wrappers.fixed_bc_wrapper import assert_frozen, module_digest, reward_transform


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(1)


def actor(architecture='native', fixed_std=.1):
    model = CoherentActor(DensityConfig(4, 2, architecture=architecture, feature_dim=6, hidden_dim=12,
        hidden_sizes=(8, 8), bottleneck=3, stationary_features=8, fixed_std=fixed_std))
    model.set_observation_stats([1., 2., 3., 4.], [2., 1., .5, 3.])
    return model


def learner_config(**extra):
    values = dict(seed=7, warm_start=True, per_action_dim=True, refine_reward=False, double_q=True,
        critic_hidden_dim=12, actor_lr=3e-4, critic_lr=3e-4, reward_lr=1e-3, beta_ratio=.03,
        reward_scale=.01, regularizer='bc_kl', gamma=.99, tau=.005, critic_grad_penalty=.1,
        max_grad_norm=None, reward_regularizer=1., freeze_check_every=1)
    values.update(extra)
    return values


def data(n=10):
    torch.manual_seed(19)
    return dict(obs=torch.randn(n, 4), actions=torch.randn(n, 2).tanh(), next_obs=torch.randn(n, 4),
        terminated=torch.zeros(n, 1), truncated=torch.zeros(n, 1), next_actions=torch.randn(n, 2).tanh(),
        is_expert=torch.cat((torch.ones(n // 2, 1), torch.zeros(n - n // 2, 1))))


def test_native_forward_loss_and_gradients_match_existing_copt():
    torch.manual_seed(22)
    existing = ActorStd(4, 2, 6, 12, action_distribution='squashed', std_parameterization='clamp', fixed_std=.1)
    existing.set_observation_stats([1., 2., 3., 4.], [2., 1., .5, 3.])
    torch.manual_seed(22)
    coherent = actor()
    batch = data()
    torch.testing.assert_close(coherent.params(batch['obs'])[0], existing.params(batch['obs'])[0], rtol=0, atol=0)
    torch.testing.assert_close(coherent.log_prob(batch['obs'], batch['actions']), existing.log_prob(batch['obs'], batch['actions']))
    one, _ = existing.bc_loss(batch['obs'], batch['actions'])
    two, _ = coherent.supervised_loss(batch['obs'], batch['actions'], 'current')
    torch.testing.assert_close(one, two)
    one.backward()
    two.backward()
    for original, changed in zip(existing.parameters(), coherent.model.parameters()):
        torch.testing.assert_close(original.grad, changed.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('architecture', ['native', 'hetstat'])
def test_faithful_variance_gradients_do_not_change_mean_training(architecture):
    model = actor(architecture, None)
    if architecture == 'hetstat':
        with torch.no_grad():
            model.mean_weights.normal_(std=.1)
    control = deepcopy(model)
    batch = data()
    model.supervised_loss(batch['obs'], batch['actions'], 'faithful')[0].backward()
    control.supervised_loss(batch['obs'], batch['actions'], 'action_mse')[0].backward()
    left, right = dict(model.named_parameters()), dict(control.named_parameters())
    for name in left:
        if 'cholesky' in name:
            assert left[name].grad.abs().sum() > 0
        elif name.endswith('policy.4.weight') or name.endswith('policy.4.bias'):
            torch.testing.assert_close(left[name].grad[:2], right[name].grad[:2], rtol=0, atol=0)
            assert left[name].grad[2:].abs().sum() > 0
        else:
            if right[name].grad is not None:
                torch.testing.assert_close(left[name].grad, right[name].grad, rtol=0, atol=0)


def test_unfreezing_variance_preserves_initial_action_distribution_and_kl():
    reference = actor()
    trained = deepcopy(reference).learn_variance()
    x = torch.randn(16, 4)
    for left, right in zip(reference.params(x), trained.params(x)):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    torch.testing.assert_close(gaussian_kl(trained, reference, x), torch.zeros(16, 1), atol=1e-6, rtol=0)
    assert trained.settings.fixed_std is None
    assert trained.model.fixed_std is None


def test_calibration_changes_variance_but_not_mean_even_after_adam_steps():
    reference = actor()
    model = deepcopy(reference).learn_variance(calibrate_only=True)
    batch = data()
    before = model.deterministic(batch['obs']).detach().clone()
    std_before = model.params(batch['obs'])[1].detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    for _ in range(8):
        optimizer.zero_grad()
        model.supervised_loss(batch['obs'], batch['actions'], 'calibrate')[0].backward()
        optimizer.step()
    torch.testing.assert_close(before, model.deterministic(batch['obs']), rtol=0, atol=0)
    assert not torch.equal(std_before, model.params(batch['obs'])[1])


@pytest.mark.parametrize('activation', ['triangle', 'sin', 'linear'])
def test_stationary_predictive_covariance_is_finite_and_bounded(activation):
    settings = DensityConfig(4, 2, hidden_sizes=(8,), bottleneck=3, stationary_features=8, activation=activation)
    model = CoherentActor(settings)
    batch = data()
    batch['obs'] *= 1e4
    loss, _ = model.supervised_loss(batch['obs'], batch['actions'])
    loss.backward()
    mean, log_std = model.params(batch['obs'])
    assert torch.isfinite(mean).all() and torch.isfinite(log_std).all()
    assert log_std.exp().min() >= np.exp(model.log_std_bounds[0]) - 1e-6
    assert log_std.exp().max() <= np.sqrt(settings.prior_variance)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.frequencies.requires_grad


def test_exact_kl_matches_gaussian_kl_and_transformed_monte_carlo():
    first = actor()
    reference = deepcopy(first)
    first.learn_variance()
    with torch.no_grad():
        first.model.policy[-1].bias[:2] += .03
    x = torch.zeros(100000, 4)
    mean, log_std = first.params(x)
    ref_mean, ref_log_std = reference.params(x)
    analytic = gaussian_kl(first, reference, x)
    expected = torch.distributions.kl_divergence(torch.distributions.Normal(mean, log_std.exp()),
        torch.distributions.Normal(ref_mean, ref_log_std.exp())).sum(-1, keepdim=True)
    torch.testing.assert_close(analytic, expected)
    with torch.no_grad():
        a, logp, _ = first.sample(x)
        estimate = (logp - reference.log_prob(x, a)).mean()
    assert float(estimate) == pytest.approx(float(analytic.detach().mean()), abs=.04)


def test_reward_prior_is_explicit_and_frozen():
    model, batch = actor(), data()
    ratio = CoherentReward(model)
    density = CoherentReward(model, 'none')
    torch.testing.assert_close(ratio(batch['obs'], batch['actions']) - density(batch['obs'], batch['actions']),
                               torch.full((10, 1), np.log(2.)), atol=3e-5, rtol=1e-5)
    digest = module_digest(ratio)
    assert_frozen(ratio, digest, .5)
    ratio.prior = 'none'
    with pytest.raises(RuntimeError, match='modified'):
        assert_frozen(ratio, digest, .5)


@pytest.mark.parametrize('regularizer', ['bc_kl', 'entropy'])
def test_bellman_regularizer_matches_actor_and_timeouts_bootstrap(regularizer, monkeypatch):
    learner = CoherentLearner(actor(), learner_config(regularizer=regularizer))
    batch = data(4)
    batch['terminated'][1] = 1
    batch['truncated'][2] = 1
    actions, logp, _ = learner.actor.sample(batch['next_obs'])
    monkeypatch.setattr(learner.actor, 'sample', lambda obs: (actions, logp, actions))
    monkeypatch.setattr(learner, 'q', lambda network, obs, action: torch.full((len(obs), 1), 2.))
    target = learner.target_values(batch)
    penalty = learner.regularization(batch['next_obs'], logp).detach()
    expected = learner.reward(batch['obs'], batch['actions']).detach() + .99 * (1 - batch['terminated']) * (2 - learner.beta_raw * penalty)
    torch.testing.assert_close(target, expected)
    torch.testing.assert_close(target[1], learner.reward(batch['obs'][1:2], batch['actions'][1:2])[0])
    assert not torch.equal(target[2], learner.reward(batch['obs'][2:3], batch['actions'][2:3])[0])


def test_critic_initialization_is_paired_across_actor_initialization_ablation():
    reference = actor()
    first = CoherentLearner(reference, learner_config())
    second = CoherentLearner(reference, learner_config(warm_start=False))
    assert module_digest(first.critic) == module_digest(second.critic)
    assert first.initial_reward_digest == second.initial_reward_digest


def test_reward_non_tensor_contract_changes_are_detected():
    learner = CoherentLearner(actor(), learner_config())
    learner.reward.scale = 1.
    with pytest.raises(RuntimeError, match='definition'):
        learner.verify_frozen()


def test_existing_native_checkpoint_import_preserves_preprocessing_and_density(tmp_path):
    from train_fixed_bc import new_bc, bc_checkpoint
    cfg = engine.configuration(['device=cpu', 'agent.bc_feature_dim=6', 'agent.bc_hidden_dim=12'])
    cfg.output_dir = str(tmp_path)
    cfg.agent.obs_dim, cfg.agent.action_dim = 4, 2
    spec = dict(env_id='Hopper-v5', obs_dim=4, action_low=[-1., -1.], action_high=[1., 1.], max_episode_steps=1000, env_kwargs={})
    observation = dict(mode='standardized', mean=[1., 2., 3., 4.], std=[2., 1., .5, 3.])
    native = new_bc(cfg, spec, observation)
    record = dict(updates=400, actor_after=module_digest(native.actor), provenance=dict(quality='test_fixture'))
    path = tmp_path / 'native.pt'
    torch.save(bc_checkpoint(cfg, spec, native, record), path)
    _, imported = engine.import_native_checkpoint(path, 'cpu')
    batch = data()
    torch.testing.assert_close(imported.deterministic(batch['obs']), native.actor.deterministic(batch['obs']), rtol=0, atol=0)
    torch.testing.assert_close(imported.log_prob(batch['obs'], batch['actions']), native.actor.log_prob(batch['obs'], batch['actions']), rtol=0, atol=0)


def test_coherent_checkpoint_runs_full_existing_offline_evaluation(tmp_path):
    from scripts import evaluate_bc_reward_generalization as evaluation
    cfg = engine.configuration(['device=cpu'])
    cfg.output_dir = str(tmp_path)
    cfg.agent.obs_dim, cfg.agent.action_dim = 4, 2
    spec = dict(env_id='Hopper-v5', obs_dim=4, action_low=[-1., -1.], action_high=[1., 1.], max_episode_steps=1000, env_kwargs={})
    path = tmp_path / 'coherent.pt'
    torch.save(engine.export_checkpoint(actor('hetstat', None), cfg, spec,
        dict(sha256='fixture', episode_ids=[1]), 4, 4), path)
    pref = tmp_path / 'preferences.npz'
    rng = np.random.default_rng(7)
    np.savez(pref, obs_1=rng.normal(size=(4, 3, 4)), obs_2=rng.normal(size=(4, 3, 4)),
        action_1=rng.uniform(-.5, .5, (4, 3, 2)), action_2=rng.uniform(-.5, .5, (4, 3, 2)), label=[0., 1., 0., 1.])
    arguments = evaluation.parser().parse_args(['--checkpoint', f'new={path}', '--script-preferences', str(pref),
        '--output', str(tmp_path / 'evaluation'), '--device', 'cpu', '--bootstrap', '4', '--no-plots'])
    evaluation.run(arguments)
    protocol = json.loads((tmp_path / 'evaluation/protocol.json').read_text())
    assert 'module/coherent.py' in protocol['source_sha256']
    assert protocol['checkpoints']['new']['reward_prior'] == 'uniform'
    arguments.resume = True
    evaluation.run(arguments)


@pytest.mark.parametrize('refine', [False, True])
def test_updates_preserve_reference_and_only_refine_reward_when_requested(refine):
    learner = CoherentLearner(actor(), learner_config(refine_reward=refine))
    batch = data()
    policy_before, reward_before = module_digest(learner.actor), module_digest(learner.reward)
    losses = learner.update(batch, batch)
    assert all(np.isfinite(v) for v in losses.values())
    assert module_digest(learner.actor) != policy_before
    assert (module_digest(learner.reward) != reward_before) == refine
    assert module_digest(learner.reference) == learner.reference_digest
    saved = deepcopy(learner.state_dict())
    restored = CoherentLearner(learner.reference, learner_config(refine_reward=refine))
    restored.load_state_dict(saved)
    assert module_digest(restored.actor) == module_digest(learner.actor)
    assert module_digest(restored.reward) == module_digest(learner.reward)


@pytest.mark.parametrize('fraction,count', [(0., 0), (.2, 2), (.5, 5), (1., 10)])
def test_replay_mixture_counts_and_roundtrip(fraction, count):
    replay = Replay(7, 4, 2)
    for i in range(11):
        replay.add(np.full(4, i), np.zeros(2), np.ones(4), False, True)
    restored = Replay(7, 4, 2)
    restored.load_state_dict(replay.state_dict())
    left, right = replay.sample(3, 'cpu'), restored.sample(3, 'cpu')
    for k in left:
        torch.testing.assert_close(left[k], right[k])
    batch = mixed_batch(replay, data(), 10, fraction, np.random.default_rng(1), 'cpu')
    assert int(batch['is_expert'].sum()) == count
    assert len(batch['obs']) == 10


def test_export_loader_and_existing_reward_evaluator_preserve_contract(tmp_path):
    model = actor('hetstat', None)
    cfg = engine.configuration(['device=cpu'])
    cfg.output_dir = str(tmp_path)
    cfg.agent.obs_dim, cfg.agent.action_dim = 4, 2
    spec = dict(env_id='Hopper-v5', obs_dim=4, action_low=[-1., -1.], action_high=[1., 1.], max_episode_steps=1000, env_kwargs={})
    checkpoint = engine.export_checkpoint(model, cfg, spec, dict(sha256='test', episode_ids=[1]), 4, 4)
    path = tmp_path / 'bc.pt'
    torch.save(checkpoint, path)
    state, reward = load_native_reward(path, 'cpu')
    obs, actions = np.ones((3, 4), dtype='float32'), np.zeros((3, 2), dtype='float32')
    raw, learned = predict_scores(obs, actions, reward, spec, 2, reward_transform(cfg))
    expected = CoherentReward(model)(torch.tensor(obs), torch.tensor(actions)).detach().numpy().flatten()
    np.testing.assert_allclose(raw, expected)
    np.testing.assert_allclose(learned, .01 * expected)
    assert_frozen(reward, module_digest(reward), state['reward_scale'])
    checkpoint['actor_observation']['std'][0] *= 2
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match='metadata'):
        load_native_reward(path, 'cpu')
