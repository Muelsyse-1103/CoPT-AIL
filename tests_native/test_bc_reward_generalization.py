import copy
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from torch.utils.data import TensorDataset

from dataset.bc_dataset import file_digest
from scripts import evaluate_bc_reward_generalization as evaluation
from scripts.evaluate_bc_reward_correlation import load_native_reward
from train_fixed_bc import bc_checkpoint, fit_bc_observation, new_bc
from wrappers.fixed_bc_wrapper import module_digest, reward_transform


@pytest.fixture
def checkpoint(tmp_path):
    torch.set_num_threads(1)
    with initialize_config_dir(config_dir=str(evaluation.ROOT/'conf'), version_base='1.3'):
        cfg = compose(config_name='fixed_bc_repaired', overrides=['device=cpu',
            'agent.bc_observation_mode=standardized', 'agent.bc_feature_dim=4', 'agent.bc_hidden_dim=8'])
    spec = dict(env_id='Hopper-v5', env_kwargs={}, max_episode_steps=1000,
                obs_dim=2, action_low=[-1.], action_high=[1.])
    cfg.agent.obs_dim, cfg.agent.action_dim = 2, 1
    cfg.output_dir = str(tmp_path/'training_fixture')
    expert = tmp_path/'expert.npz'
    np.savez(expert, episode_id=np.array([9]), metadata_json=json.dumps(dict(source_dataset='test/expert')))
    cfg.expert.path = str(expert)
    data = TensorDataset(torch.tensor([[0., 1.], [1., 3.], [2., 2.]]), torch.zeros(3, 1))
    torch.manual_seed(42)
    agent = new_bc(cfg, spec, fit_bc_observation(data))
    record = dict(updates=400, actor_after=module_digest(agent.actor), provenance=dict(
        quality='test_fixture', sha256=file_digest(expert), episode_ids=[9]))
    state = bc_checkpoint(cfg, spec, agent, record)
    path = tmp_path/'bc.pt'
    torch.save(state, path)
    return path, state, agent, expert


class ActionReward(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)

    def forward(self, obs, actions):
        return actions[:, :1]+self.anchor


SPEC = dict(env_id='Hopper-v5', obs_dim=2, action_low=[-1.], action_high=[1.])


def preference_file(path, labels=(1., 0., .5)):
    n = len(labels)
    np.savez(path, obs_1=np.zeros((n, 2, 2)), obs_2=np.ones((n, 2, 2)),
        action_1=np.arange(n)[:, None, None]*np.ones((n, 2, 1))*.1,
        action_2=np.arange(n)[:, None, None]*np.ones((n, 2, 1))*.1+.1, label=np.asarray(labels))
    return path


def test_standardized_loader_and_actual_learning_transform_match_training(checkpoint):
    path, state, agent, _ = checkpoint
    loaded, reward = load_native_reward(path, 'cpu')
    x, a = np.array([[.5, 2.], [2., 3.]], dtype='float32'), np.array([[.1], [-.2]], dtype='float32')
    raw, learned = evaluation.predict_scores(x, a, reward, state['spec'], 1, reward_transform(agent.args))
    expected = agent.actor.log_prob(torch.tensor(x), torch.tensor(a)).detach().numpy().ravel()
    np.testing.assert_allclose(raw, expected, rtol=1e-6)
    np.testing.assert_allclose(learned, .01*expected, rtol=1e-6)
    assert loaded['actor_observation'] == reward.observation_settings()
    assert module_digest(agent.actor) == state['pretraining']['actor_after']


@pytest.mark.parametrize('field', ['actor_architecture', 'actor_distribution', 'actor_observation'])
def test_corrupt_checkpoint_contract_is_rejected(checkpoint, tmp_path, field):
    _, state, _, _ = checkpoint
    corrupt = copy.deepcopy(state)
    if field == 'actor_architecture':
        corrupt[field]['hidden_dim'] += 1
    elif field == 'actor_distribution':
        corrupt[field]['fixed_std'] = .2
    else:
        corrupt[field]['mean'][0] += 1
    path = tmp_path/'corrupt.pt'
    torch.save(corrupt, path)
    with pytest.raises(ValueError):
        load_native_reward(path, 'cpu')


def test_d4rl_excludes_unknown_first_episode_and_tail_and_splits_discontinuities(tmp_path):
    path = tmp_path/'replay.npz'
    obs = np.arange(14).reshape(7, 2).astype('float32')
    following = np.concatenate([obs[1:], obs[-1:]])
    following[3] = 100
    np.savez(path, observations=obs, actions=np.zeros((7, 1)), rewards=np.ones(7),
             terminals=np.array([0, 1, 0, 0, 0, 1, 0]), next_observations=following)
    episodes, manifest = evaluation.load_d4rl(path, 'hopper-medium-replay-v2', SPEC)
    assert [len(e['rewards']) for e in episodes] == [2, 2, 2, 1]
    assert [e['complete'] for e in episodes] == [False, False, False, False]
    assert manifest['compatibility'] == 'cross_version_diagnostic'
    with np.load(path) as z:
        arrays = dict(z)
    del arrays['next_observations']
    np.savez(path, **arrays)
    episodes, _ = evaluation.load_d4rl(path, 'hopper-medium-replay-v2', SPEC)
    assert [e['complete'] for e in episodes] == [False, True, False]
    arrays['terminals'][0] = 2
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match='binary'):
        evaluation.load_d4rl(path, 'v2', SPEC)


def test_scoring_preserves_tails_windows_and_does_not_use_true_rewards():
    eps = [dict(group='d4rl', episode_id=i, episode_key=f'd4rl:{i}', complete=i > 0,
                observations=np.zeros((3, 2)), actions=np.array([[.1], [.2], [.3]]),
                rewards=np.array([1., 2., 3.])) for i in range(3)]
    transform = lambda value: .01*value
    er, wr, raw = evaluation.score_trajectories(eps, ActionReward(), SPEC, 2, 2, .5, transform)
    assert len(wr) == 3
    assert er[0]['true_discounted_return'] == 2.75
    assert er[0]['predicted_return'] == pytest.approx(.006)
    assert er[0]['predicted_discounted_return'] == pytest.approx(.00275)
    assert len(raw['d4rl:0:learning_reward']) == 3
    eps[0]['rewards'][:] = -100
    er2, _, _ = evaluation.score_trajectories(eps, ActionReward(), SPEC, 3, 2, .5, transform)
    assert er2[0]['predicted_return'] == er[0]['predicted_return']
    summary = evaluation.summarize_trajectories(er, wr, 0, 42)
    assert summary['full_return']['episodes'] == 2
    assert summary['all_segments_diagnostic']['episodes'] == 3


def test_preference_dedup_handles_reversed_pairs_and_rejects_conflicting_labels(tmp_path):
    first = preference_file(tmp_path/'train.npz', labels=(1., 0.))
    with np.load(first) as z:
        d = dict(z)
    reverse = {f'{k}_{side}': d[f'{k}_{3-side}'] for k in ('obs', 'action') for side in (1, 2)}
    reverse['label'] = 1-d['label']
    second = tmp_path/'eval.npz'
    np.savez(second, **reverse)
    data, records, info = evaluation.prepare_preferences([first, second], SPEC)
    assert len(data['label']) == 2 and info['removed_duplicate_pairs'] == 2
    assert info['trajectory_independence_verified'] is False
    reverse['label'] = d['label']
    np.savez(second, **reverse)
    with pytest.raises(ValueError, match='Conflicting'):
        evaluation.prepare_preferences([first, second], SPEC)


def test_preferences_connected_components_capture_single_shared_segment(tmp_path):
    path = preference_file(tmp_path/'pairs.npz', labels=(1., 0., 1.))
    with np.load(path) as z:
        data = dict(z)
    for key in ('obs', 'action'):
        data[f'{key}_1'][1] = data[f'{key}_2'][0]
    np.savez(path, **data)
    _, rows, info = evaluation.prepare_preferences([path], SPEC)
    assert rows[0]['component'] == rows[1]['component']
    assert info['components'] == 2


def test_preference_majority_baseline_balancing_and_ties():
    stats = evaluation.preference_metrics([0., 0., 0., 1., .5], [-1., -1., -1., -1., 0.])
    assert stats['accuracy'] == .75 and stats['majority_baseline'] == .75
    assert stats['balanced_accuracy'] == .5 and stats['label_ties'] == 1
    ties = evaluation.preference_metrics([0., 1.], [0., 0.])
    assert ties['accuracy'] == ties['balanced_accuracy'] == .5
    assert evaluation.preference_metrics([.5], [0.])['accuracy'] is None


def test_preference_score_has_consistent_direction_raw_arrays_and_deterministic_ci(tmp_path):
    path = preference_file(tmp_path/'pairs.npz', labels=(1., 1., 1.))
    data, records, _ = evaluation.prepare_preferences([path], SPEC)
    output = evaluation.score_preferences(data, records, ActionReward(), SPEC, 2, .99, lambda a: a*.01, 30, 42)
    repeated = evaluation.score_preferences(data, records, ActionReward(), SPEC, 2, .99, lambda a: a*.01, 30, 42)
    rows, stats, arrays = output
    assert stats['accuracy'] == 1 and stats['ci95'] == repeated[1]['ci95']
    assert rows[0]['margin_2_minus_1'] > 0
    np.testing.assert_allclose(arrays['learning_reward_2'], arrays['raw_density_reward_2']*.01)
    data['label'][:] = 0
    changed = evaluation.score_preferences(data, records, ActionReward(), SPEC, 2, .99, lambda a: a*.01, 0, 42)
    np.testing.assert_array_equal(changed[2]['learning_reward_2'], arrays['learning_reward_2'])
    assert changed[1]['accuracy'] == 0


def test_objective_run_relocation_verifies_hash_and_requires_all_requested_snapshots(tmp_path):
    root = tmp_path/'copied'
    checkpoint_path = root/'B1/standardized_s0/snapshots/u400/attempt_001/bc.pt'
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_bytes(b'test receipt')
    evaluation.write_csv(root/'summary.csv', [dict(condition='B1', seed=0, updates=400,
        checkpoint='/remote/run/B1/standardized_s0/snapshots/u400/attempt_001/bc.pt',
        checkpoint_sha256=file_digest(checkpoint_path))])
    assert evaluation.discover_checkpoints(root, 'B1', [0], [400]) == {'B1_s0_u400': checkpoint_path}
    with pytest.raises(ValueError, match='receipt'):
        evaluation.discover_checkpoints(root, 'B1', [0], [400, 4000])
    checkpoint_path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='hash'):
        evaluation.discover_checkpoints(root, 'B1', [0], [400])


def test_cli_check_only_and_real_standardized_evaluation_preserve_files(checkpoint, tmp_path):
    path, state, _, _ = checkpoint
    pref = preference_file(tmp_path/'pairs.npz')
    out = tmp_path/'results'
    args = evaluation.parser().parse_args(['--checkpoint', f'early={path}',
        '--script-preferences', str(pref), '--script-preferences', str(pref), '--output', str(out),
        '--bootstrap', '30', '--threads', '1', '--no-plots', '--check-only'])
    before = file_digest(path)
    plan = evaluation.run(args)
    assert not out.exists()
    assert plan['preferences']['script']['unique_pairs'] == 3
    assert plan['preferences']['script']['removed_duplicate_pairs'] == 3
    args.check_only = False
    result = evaluation.run(args)
    assert result['early']['frozen_verified']
    assert (out/'early/preference_script/scores.npz').is_file()
    assert json.loads((out/'summary.json').read_text())['training_steps'] == 0
    assert file_digest(path) == before
    with pytest.raises(FileExistsError):
        evaluation.run(args)


def test_cli_d4rl_hdf5_saves_complete_and_diagnostic_returns(checkpoint, tmp_path):
    path, _, _, _ = checkpoint
    source = tmp_path/'synthetic_replay.hdf5'
    with h5py.File(source, 'w') as f:
        f['observations'] = np.arange(16).reshape(8, 2).astype('float32')*.1
        f['actions'] = np.zeros((8, 1), dtype='float32')
        f['rewards'] = np.arange(8, dtype='float64')
        f['terminals'] = np.array([0, 1, 0, 1, 0, 1, 0, 0])
    output = tmp_path/'evaluation'
    args = evaluation.parser().parse_args(['--checkpoint', f'early={path}', '--d4rl', str(source),
        '--window-length', '2', '--output', str(output), '--bootstrap', '0', '--threads', '1', '--no-plots'])
    evaluation.run(args)
    summary = json.loads((output/'early/d4rl/summary.json').read_text())
    assert summary['complete_episodes'] == 2 and summary['incomplete_episodes'] == 2
    with np.load(output/'early/d4rl/scores.npz') as z:
        assert 'd4rl:3:true_reward' in z.files


def test_budget_pairing_requires_same_seed_and_training_configuration():
    base = dict(seed=0, updates=400, training_settings={'actor_lr': .0003},
        training_provenance={'sha256': 'same'}, architecture={}, distribution={}, observation={}, reward_transform={})
    info = {'early': base, 'late': dict(base, updates=4000),
            'different_lr': dict(base, updates=12000, training_settings={'actor_lr': .0001})}
    rows = [dict(model=name, dataset='script', metric='accuracy', value=value)
            for name, value in [('early', .8), ('late', .6), ('different_lr', .9)]]
    pairs = evaluation.paired_changes(rows, info)
    assert len(pairs) == 1 and pairs[0]['late_model'] == 'late'
    assert pairs[0]['change'] == pytest.approx(-.2)


def test_minari_excludes_training_and_reserved_episodes_remain_unread(checkpoint, tmp_path):
    path, state, _, expert = checkpoint
    directory = tmp_path/'corpus'
    directory.mkdir()
    spec = state['spec']
    meta = dict(dataset_id='test/expert', env_spec=json.dumps(dict(id=spec['env_id'], kwargs={}, max_episode_steps=1000)),
        observation_space=json.dumps(dict(shape=[2])), action_space=json.dumps(dict(low=[-1.], high=[1.])))
    (directory/'metadata.json').write_text(json.dumps(meta))
    corpus = directory/'main_data.hdf5'
    with h5py.File(corpus, 'w') as f:
        for i in range(12):
            f.create_group(f'episode_{i}')
    args = evaluation.parser().parse_args(['--checkpoint', f'early={path}', '--minari', f'expert={corpus}',
        '--expert', str(expert), '--episodes-per-group', '2', '--reserve-per-group', '2', '--output', str(tmp_path/'out')])
    _, manifest = evaluation.prepare_minari(args, {'early': state}, spec)
    split = manifest['expert']['split']
    assert 9 not in split['evaluation']+split['reserved']
    # prepare_minari only inspects names: all groups still have no episode arrays.
    for i in split['evaluation']:
        with h5py.File(corpus, 'a') as f:
            g = f[f'episode_{i}']
            g['observations'] = np.zeros((3, 2))
            g['actions'] = np.zeros((2, 1))
            g['rewards'] = np.ones(2)
            g['terminations'] = np.array([0, 0])
            g['truncations'] = np.array([0, 1])
    args.bootstrap, args.no_plots, args.threads = 0, True, 1
    evaluation.run(args)  # would fail if malformed reserved episode bodies were loaded
    assert not json.loads((args.output/'summary.json').read_text())['reserved_episodes_loaded']
