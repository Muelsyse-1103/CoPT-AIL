"""Behavioral tests for the isolated reward benchmark; no external downloads."""
from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from csil_reference import experiment as engine
from csil_reference.models import ActorSettings, ReferenceActor
from dataset.bc_dataset import file_digest
from module.coherent import CoherentReward
from reward_benchmark import FAMILY
from reward_benchmark.common import ROOT, digest, load_config, write_json
from reward_benchmark.learner import DecoupledLearner
from reward_benchmark.metrics import evaluate_rows, pair_metrics, spearman
from reward_benchmark.pool import FIELDS, load_pool, validate_trajectory
from reward_benchmark.scoring import discounted
from wrappers.fixed_bc_wrapper import module_digest


@pytest.fixture(autouse=True)
def protected_sources():
    torch.set_num_threads(1)
    before = {p: file_digest(ROOT / p) for p in engine.SOURCES}
    yield
    assert before == {p: file_digest(ROOT / p) for p in engine.SOURCES}


def metric(truth, prediction, **kwargs):
    return pair_metrics(truth, prediction, [f'e{i}' for i in range(len(truth))], ['policy'] * len(truth), **kwargs)


@pytest.mark.parametrize('prediction,expected', [([1, 2, 3], 1.), ([3, 2, 1], 0.), ([2, 2, 2], .5)])
def test_pair_direction_and_predicted_ties(prediction, expected):
    result = metric([10, 20, 30], prediction, bootstrap=20)
    assert result['pairs'] == 3
    assert result['agreement'] == expected
    assert result['ci95'] == pytest.approx([expected, expected])


def test_true_ties_gaps_and_hard_pairs():
    result = metric([0, 0, 2, 10], [0, 0, 2, 10], min_gap=1, max_gap=3)
    assert result['pairs'] == 2 and result['agreement'] == 1
    assert metric([1, 1], [0, 2])['agreement'] is None
    assert metric([0, 1], [0, 1], min_gap=2)['ci95'] is None


def test_spearman_ties_and_undefined_constant():
    assert spearman([1, 1, 2, 3], [8, 8, 7, 5]) == pytest.approx(-1)
    assert spearman([1, 2, 3], [0, 0, 0]) is None


def test_cluster_bootstrap_not_pair_sample_count():
    result = pair_metrics([1, 2, 3, 4], [4, 2, 1, 3], ['s1', 's1', 's2', 's2'], ['a'] * 4, bootstrap=100, seed=7)
    assert result['pairs'] == 6 and result['clusters'] == 2
    assert result == pair_metrics([1, 2, 3, 4], [4, 2, 1, 3], ['s1', 's1', 's2', 's2'], ['a'] * 4, bootstrap=100, seed=7)
    one = pair_metrics([1, 2, 3], [1, 2, 3], ['same'] * 3, ['a'] * 3)
    assert one['ci95'] is None


def test_macro_does_not_weight_strata_by_number_of_pairs():
    result = pair_metrics([0, 1, 2, 3], [0, 1, 2, -1], list('abcd'), ['weak'] * 3 + ['strong'])
    assert result['macro_agreement'] == pytest.approx(np.mean([v['agreement'] for v in result['strata'].values()]))
    assert len(result['strata']) == 2


def test_discount_starts_at_zero_and_retains_negative_offset():
    assert discounted([4, 2, 1], .5) == 5.25
    assert discounted([-2, -2, -2], .5) == -3.5


def make_actor(seed):
    torch.manual_seed(seed)
    actor = ReferenceActor(ActorSettings(4, 2, hidden_sizes=(8, 8), bottleneck=3, stationary_features=8))
    with torch.no_grad():
        actor.mean_weights.normal_(std=.1)
    actor.set_observation_stats([1., 2., 3., 4.], [2., 1., .5, 3.])
    return actor


def learner_cfg():
    cfg = engine.configuration()
    cfg.rl.critic_hidden_dim = 16
    cfg.rl.freeze_check_every = 1
    return engine.learner_config(cfg)


def test_changing_reward_preserves_actor_kl_and_initial_critic():
    initial, reference = make_actor(1), make_actor(2)
    cfg = learner_cfg()
    a = DecoupledLearner(initial, reference, CoherentReward(make_actor(3)), cfg)
    b = DecoupledLearner(initial, reference, CoherentReward(make_actor(4)), cfg)
    assert module_digest(a.actor) == module_digest(b.actor) == module_digest(initial)
    assert module_digest(a.reference) == module_digest(b.reference) == module_digest(reference)
    assert module_digest(a.critic) == module_digest(b.critic)
    assert module_digest(a.reward) != module_digest(b.reward)
    assert module_digest(a.actor) != module_digest(a.reference)


def test_optimization_does_not_mutate_reward_reference_or_external_inputs():
    initial, reference, reward = make_actor(1), make_actor(2), CoherentReward(make_actor(3))
    before = [module_digest(m) for m in (initial, reference, reward)]
    learner = DecoupledLearner(initial, reference, reward, learner_cfg())
    x = torch.randn(8, 4)
    batch = dict(obs=x, actions=torch.randn(8, 2).tanh(), next_obs=x + .1,
                 terminated=torch.zeros(8, 1), truncated=torch.zeros(8, 1), is_expert=torch.zeros(8, 1))
    learner.update(batch, batch)
    assert module_digest(learner.actor) != before[0]
    assert [module_digest(m) for m in (initial, reference, reward)] == before
    assert module_digest(learner.reference) == before[1]
    assert module_digest(learner.reward) == before[2]
    learner.verify_frozen()
    learner.assert_storage_isolated(initial, reference, reward)


@pytest.mark.parametrize('setting,value', [('refine_reward', True), ('warm_start', False), ('regularizer', 'entropy')])
def test_decoupled_learner_rejects_confounded_modes(setting, value):
    actor = make_actor(1)
    cfg = learner_cfg(); cfg[setting] = value
    with pytest.raises(ValueError, match='Isolated comparison'):
        DecoupledLearner(actor, actor, CoherentReward(actor), cfg)


def tiny_pool(tmp_path):
    spec = dict(obs_dim=1, action_low=[-1.], action_high=[1.], max_episode_steps=3)
    arrays = dict(obs=np.array([[0], [1], [0], [1]], np.float32), next_obs=np.array([[1], [2], [1], [2]], np.float32),
                  actions=np.array([[-1], [-1], [1], [1]], np.float32), true_rewards=np.array([2., 2., 1., 1.]),
                  terminated=np.array([False, True, False, True]), truncated=np.zeros(4, bool), offsets=np.array([0, 2, 4]))
    rows = [dict(uid=f'e{i}', cluster=f'e{i}', source='expert', family='expert', mode='recorded', split='dev', length=2,
                 health='terminated', terminated=True, truncated=False, displacement=None) for i in range(2)]
    np.savez_compressed(tmp_path / 'trajectories.npz', **arrays)
    manifest = dict(format=FAMILY, spec=spec, rows=rows, data_sha256=file_digest(tmp_path / 'trajectories.npz'),
                    provenance=dict(train_ids=[9], source_dataset='fixture'))
    manifest['signature'] = digest(manifest)
    write_json(tmp_path / 'manifest.json', manifest)
    return manifest, arrays


def test_frozen_pool_detects_array_modification(tmp_path):
    _, arrays = tiny_pool(tmp_path)
    load_pool(tmp_path)
    arrays['actions'][0] = 0
    np.savez_compressed(tmp_path / 'trajectories.npz', **arrays)
    with pytest.raises(ValueError, match='hash mismatch'):
        load_pool(tmp_path)


def test_frozen_pool_detects_metadata_modification(tmp_path):
    manifest, _ = tiny_pool(tmp_path)
    manifest['rows'][0]['split'] = 'test'
    write_json(tmp_path / 'manifest.json', manifest)
    with pytest.raises(ValueError, match='manifest changed'):
        load_pool(tmp_path)


def test_pool_rejects_cross_split_seed_overlap_even_with_valid_hash(tmp_path):
    manifest, _ = tiny_pool(tmp_path)
    manifest.pop('signature')
    manifest['rows'][1].update(split='test', cluster='e0')
    manifest['signature'] = digest(manifest)
    write_json(tmp_path / 'manifest.json', manifest)
    with pytest.raises(ValueError, match='clusters overlap'):
        load_pool(tmp_path)


@pytest.mark.parametrize('change', ['actions', 'boundary', 'continuity'])
def test_factual_trajectory_validation(tmp_path, change):
    manifest, arrays = tiny_pool(tmp_path)
    trajectory = {k: arrays[k][:2].copy() for k in FIELDS}
    if change == 'actions':
        trajectory['actions'][0] = 1.2
    elif change == 'boundary':
        trajectory['terminated'][0] = True
    else:
        trajectory['next_obs'][0] = -20
    with pytest.raises(ValueError):
        validate_trajectory(trajectory, manifest['spec'])


def test_cross_scoring_uses_factual_actions_and_does_not_rollout(tmp_path, monkeypatch):
    from reward_benchmark import scoring
    pool = tmp_path / 'pool'; pool.mkdir()
    manifest, _ = tiny_pool(pool)
    class ActionReward(torch.nn.Module):
        def forward(self, obs, actions):
            return actions[:, :1]
    receipt = dict(spec=manifest['spec'], train_ids=[9], source_dataset='fixture', inputs=[],
                   candidates=[dict(id='candidate', path='unused', sha256='fixture', updates=400, seed=0)],
                   reward_definition=dict(external_scale=1.))
    monkeypatch.setattr(scoring, 'check', lambda *a, **kw: receipt)
    monkeypatch.setattr(scoring, 'load_bc', lambda *a, **kw: (None, None, ActionReward()))
    settings = dict(gamma=.5, min_gap=0., hard_gap=3., bootstrap=20, seed=0)
    table = scoring.score(dict(evaluation=settings), pool, tmp_path / 'scores')
    assert table[0]['agreement'] == 0.  # True-best expert has the actual action -1.
    report = json.loads((tmp_path / 'scores/scores.json').read_text())
    assert report['candidates'][0]['trajectories'][0]['learned_discounted'] == -1.5
    assert report['candidates'][0]['trajectories'][0]['true_discounted'] == 3.
    with pytest.raises(FileExistsError):
        scoring.score(dict(evaluation=settings), pool, tmp_path / 'scores')


def test_config_rejects_split_seed_overlap(tmp_path):
    path = ROOT / 'conf/reward_benchmark/hopper_clean5.local.json'
    config = json.loads(path.read_text())
    config['pool']['reset_seeds']['test'][0] = config['pool']['reset_seeds']['dev'][0]
    write_json(tmp_path / 'config.json', config)
    with pytest.raises(ValueError, match='reset seeds overlap'):
        load_config(tmp_path / 'config.json')


def test_nonfinite_scores_are_rejected():
    with pytest.raises(ValueError, match='Nonfinite'):
        metric([1., 2.], [float('nan'), 1.])


def test_metrics_keep_objective_and_health_diagnostics_separate():
    rows = [dict(true_return=10., true_discounted=1., learned_discounted=1., cluster='a', family='bc', mode='stochastic', health='terminated'),
            dict(true_return=2., true_discounted=2., learned_discounted=2., cluster='b', family='bc', mode='stochastic', health='terminated')]
    result = evaluate_rows(rows, 0., 10.)
    assert result['true_return/all']['agreement'] == 0
    assert result['true_discounted/all']['agreement'] == 1
    assert result['true_return/by_health']['terminated']['pairs'] == 1


def report_fixture(tmp_path, *, smoke=True, different_kl=False, duplicate=False):
    candidates = [dict(candidate=dict(id=name, sha256=name, updates=400 + i * 400, seed=0),
                        metrics={'true_return/all': dict(agreement=.6 + i * .1), 'true_return/hard': dict(agreement=.5)})
                  for i, name in enumerate(('a', 'b'))]
    scores = dict(format=FAMILY, split='dev', candidates=candidates)
    scores['signature'] = digest(scores)
    write_json(tmp_path / 'scores.json', scores)
    for i, name in enumerate(('a', 'b', 'a') if duplicate else ('a', 'b')):
        directory = tmp_path / 'rl' / str(i)
        roles = dict(reward=dict(sha256=name), initial_actor=dict(sha256='fixed-initial'),
                     kl_reference=dict(sha256='different' if different_kl and i else 'fixed-kl'))
        protocol = dict(config=dict(seed=0, gamma=.99), roles=roles, train={}, code_hashes={}, runtime={})
        protocol['signature'] = digest(protocol)
        endpoint = dict(deterministic=dict(mean_return=10. + i), stochastic=dict(mean_return=5. + i))
        row = dict(format=FAMILY, kind='isolated_frozen_reward_rl', candidate=name, roles=roles,
                   signature=protocol['signature'], complete=True, step=8, target_steps=8, smoke=smoke,
                   reference_unchanged=True, reward_unchanged=True, rl_seed=0,
                   rows=[dict(step=0, **endpoint), dict(step=8, **endpoint)])
        write_json(directory / 'protocol.json', protocol)
        write_json(directory / 'summary.json', row)


def test_join_keeps_smoke_out_of_learning_correlations(tmp_path):
    from reward_benchmark.report import join
    report_fixture(tmp_path)
    result = join(tmp_path / 'scores.json', tmp_path / 'rl', tmp_path / 'joined.json')
    assert result['complete_matrix'] and result['smoke']
    assert all(v is None for v in result['reward_accuracy_vs_rl_spearman'].values())


@pytest.mark.parametrize('options,match', [(dict(different_kl=True), 'controls'), (dict(duplicate=True), 'Duplicate')])
def test_join_rejects_confounded_or_duplicate_jobs(tmp_path, options, match):
    from reward_benchmark.report import join
    report_fixture(tmp_path, **options)
    with pytest.raises(ValueError, match=match):
        join(tmp_path / 'scores.json', tmp_path / 'rl', tmp_path / 'joined.json')


def test_join_rejects_stale_endpoint_evaluation(tmp_path):
    from reward_benchmark.common import read_json
    from reward_benchmark.report import join
    report_fixture(tmp_path)
    path = tmp_path / 'rl/0/summary.json'
    row = read_json(path)
    row['rows'][-1]['step'] = 4
    write_json(path, row)
    with pytest.raises(ValueError, match='endpoint evaluation'):
        join(tmp_path / 'scores.json', tmp_path / 'rl', tmp_path / 'joined.json')
