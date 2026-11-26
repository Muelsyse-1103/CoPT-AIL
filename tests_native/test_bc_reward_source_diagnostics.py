import copy
import hashlib
import io
import json

import h5py
import numpy as np
import pytest

from dataset.bc_dataset import file_digest
from scripts import bc_reward_source_diagnostics as source
from scripts import evaluate_bc_reward_generalization as evaluation
from tests_native.test_bc_reward_generalization import checkpoint, preference_file


@pytest.fixture
def matching_data(tmp_path):
    obs = np.arange(24, dtype='float32').reshape(12, 2)*.1
    actions = np.array([0, 1, -.2, .3, 0, 0, 0, -.4, .5, .6, 0, 0], dtype='float32')[:, None]
    rewards = np.arange(12, dtype='float64')
    path = tmp_path/'replay.npz'
    np.savez(path, observations=obs, actions=actions, rewards=rewards,
             terminals=np.isin(np.arange(12), [5, 11]))
    starts = {1: [1, 2], 2: [7, 8]}
    data = {'label': np.ones(2)}
    for side in (1, 2):
        data[f'obs_{side}'] = np.stack([obs[i:i+2] for i in starts[side]])
        data[f'action_{side}'] = np.stack([np.clip(actions[i:i+2], -.999, .999) for i in starts[side]])
    records = [dict(component=i) for i in range(2)]
    return path, data, records


def test_source_matching_recovers_original_actions_rewards_and_trajectory_groups(matching_data):
    path, data, records = matching_data
    original, grouped, mapping, arrays, info = source.match_preferences(data, records, source.read_replay(path), require_script_agreement=True)
    assert info['all_matches_unique'] and info['script_or_human_label_agreement'] == 1
    assert mapping[0]['true_return_gap'] == 12
    assert mapping[0]['start_1'] == 1 and mapping[0]['start_2'] == 7
    assert original['action_1'][0, 0, 0] == 1
    assert data['action_1'][0, 0, 0] == np.float32(.999)
    assert np.array_equal(arrays['true_rewards_2'][0], [7, 8])
    assert grouped[0]['component'] == grouped[1]['component']
    assert records[1]['component'] == 1  # original records are preserved


def test_source_matching_rejects_partial_ambiguous_and_cross_episode_matches(matching_data):
    path, data, records = matching_data
    replay = source.read_replay(path)
    wrong = copy.deepcopy(data)
    wrong['obs_1'][0, 1, 0] += .0001
    with pytest.raises(ValueError, match='found 0'):
        source.match_preferences(wrong, records, replay)
    ambiguous = copy.deepcopy(replay)
    ambiguous['observations'][9:11] = replay['observations'][1:3]
    ambiguous['actions'][9:11] = replay['actions'][1:3]
    with pytest.raises(ValueError, match='found 2'):
        source.match_preferences(data, records, ambiguous)
    crossing = copy.deepcopy(data)
    crossing['obs_1'][0] = replay['observations'][5:7]
    crossing['action_1'][0] = np.clip(replay['actions'][5:7], -.999, .999)
    with pytest.raises(ValueError, match='crosses'):
        source.match_preferences(crossing, records, replay)


def test_script_reward_agreement_is_checked_but_human_disagreement_is_allowed(matching_data):
    path, data, records = matching_data
    data['label'][:] = 0
    replay = source.read_replay(path)
    with pytest.raises(ValueError, match='script preference labels'):
        source.match_preferences(data, records, replay, require_script_agreement=True)
    assert source.match_preferences(data, records, replay)[-1]['script_or_human_label_agreement'] == 0


def test_gap_strata_and_action_comparison_preserve_aligned_labels():
    rows = [dict(pair_id=i, label_segment2=float(i % 2), margin_2_minus_1=m)
            for i, m in enumerate([-.2, .1, .4, 0.])]
    mapping = [dict(pair_id=i, true_return_gap=g, absolute_return_gap=abs(g), action_clipped=i % 2 == 0,
                    source_episode_1=i, source_episode_2=i+10) for i, g in enumerate([-1., 40., -100., 200.])]
    stats = {}
    wrong = source.gap_diagnostics(rows, stats, mapping, [36, 79, 129], evaluation.preference_metrics)
    assert [r['pairs'] for r in stats['gap_strata']] == [1, 1, 1, 1]
    assert len(wrong) == 1 and wrong[0]['pair_id'] == 2
    changed = copy.deepcopy(rows)
    changed[2]['margin_2_minus_1'] = -.4
    changed[2]['correctness'] = 1.
    paired, result = source.compare_action_variants(rows, changed, evaluation.preference_metrics)
    assert result['accuracy_change'] == .25 and result['prediction_change_fraction'] == .25
    assert paired[2]['true_return_gap'] == -100


def test_fixed_minari_ids_ignore_random_counts_and_reject_training_overlap(checkpoint, tmp_path):
    path, state, _, expert = checkpoint
    corpus = tmp_path/'main_data.hdf5'
    with h5py.File(corpus, 'w') as f:
        for i in range(12):
            f.create_group(f'episode_{i}')
    metadata = dict(dataset_id='test/expert', env_spec=json.dumps(dict(id='Hopper-v5', kwargs={}, max_episode_steps=1000)),
        observation_space=json.dumps(dict(shape=[2])), action_space=json.dumps(dict(low=[-1.], high=[1.])))
    (tmp_path/'metadata.json').write_text(json.dumps(metadata))
    plan = dict(format='bc-minari-fixed-dev-v1', groups=dict(expert=dict(dataset_id='test/expert',
        sha256=file_digest(corpus), evaluation=[1, 2], reserved=[3, 4])))
    plan_path = tmp_path/'ids.json'
    plan_path.write_text(json.dumps(plan))
    args = evaluation.parser().parse_args(['--checkpoint', f'early={path}', '--minari', f'expert={corpus}',
        '--expert', str(expert), '--minari-plan', str(plan_path), '--episodes-per-group', '999', '--output', str(tmp_path/'run')])
    _, manifests = evaluation.prepare_minari(args, {'early': state}, state['spec'])
    assert manifests['expert']['split']['evaluation'] == [1, 2]
    plan['groups']['expert']['evaluation'] = [1, 9]
    plan_path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match='overlaps'):
        evaluation.prepare_minari(args, {'early': state}, state['spec'])


def test_source_matched_cli_saves_both_variants_strata_and_reuses_verified_outputs(checkpoint, matching_data, tmp_path, monkeypatch):
    ckpt, _, _, _ = checkpoint
    replay, data, _ = matching_data
    preference = tmp_path/'pairs.npz'
    np.savez(preference, **data)
    out = tmp_path/'run'
    args = evaluation.parser().parse_args(['--checkpoint', f'early={ckpt}', '--script-preferences', str(preference),
        '--preference-replay', str(replay), '--output', str(out), '--bootstrap', '0', '--threads', '1', '--no-plots'])
    result = evaluation.run(args)
    assert result['early']['metrics']['preference_script_original']['action_variant'] == 'original'
    assert len(result['early']['metrics']['preference_script']['gap_strata']) == 4
    assert (out/'preference_sources/script/matches.csv').is_file()
    assert (out/'early/script_action_comparison.csv').is_file()
    assert result['early']['metrics']['preference_script']['ci95'] is None
    args.resume = True
    monkeypatch.setattr(evaluation, 'predict_scores', lambda *a, **k: pytest.fail('Resume recomputed frozen scores'))
    assert evaluation.run(args) == result
    args.gamma = .9
    with pytest.raises(ValueError, match='mismatch'):
        evaluation.run(args)


def test_resume_rejects_changed_completed_artifacts(checkpoint, tmp_path):
    path, _, _, _ = checkpoint
    pref = preference_file(tmp_path/'pairs.npz')
    args = evaluation.parser().parse_args(['--checkpoint', f'early={path}', '--script-preferences', str(pref),
        '--output', str(tmp_path/'run'), '--bootstrap', '0', '--threads', '1', '--no-plots'])
    evaluation.run(args)
    (args.output/'early/preference_script/pairs.csv').write_text('tampered')
    args.resume = True
    with pytest.raises(ValueError, match='artifact differs'):
        evaluation.run(args)


def test_resume_preserves_incomplete_attempt_and_writes_a_fresh_attempt(checkpoint, tmp_path):
    path, _, _, _ = checkpoint
    pref = preference_file(tmp_path/'pairs.npz')
    args = evaluation.parser().parse_args(['--checkpoint', f'early={path}', '--script-preferences', str(pref),
        '--output', str(tmp_path/'run'), '--bootstrap', '0', '--threads', '1', '--no-plots'])
    evaluation.run(args)
    original = file_digest(args.output/'early/summary.json')
    (args.output/'completed/early.json').unlink()  # emulate interruption before completion receipt
    args.resume = True
    evaluation.run(args)
    assert file_digest(args.output/'early/summary.json') == original
    assert (args.output/'early_attempt_002/summary.json').is_file()


def test_replay_download_checks_hash_and_preserves_existing_files(tmp_path, monkeypatch):
    from scripts import prepare_bc_reward_eval_data as download
    payload = b'test-only download payload'
    monkeypatch.setattr(download, 'D4RL_SHA256', hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(download.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(payload))
    path = tmp_path/'replay.hdf5'
    download.prepare_replay(path)
    assert path.read_bytes() == payload
    path.write_bytes(b'previous file')
    with pytest.raises(ValueError, match='preserved'):
        download.prepare_replay(path)
    assert path.read_bytes() == b'previous file'
    monkeypatch.setattr(download.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(b'wrong payload'))
    with pytest.raises(ValueError, match='hash differs'):
        download.prepare_replay(tmp_path/'new.hdf5')
    assert not (tmp_path/'new.hdf5').exists()
    assert not list(tmp_path.glob('*.partial'))
