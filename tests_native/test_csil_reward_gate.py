"""Pre-RL reward ranking gate: unit rules, real tiny BC sources, and the gated RL entrypoint."""
import hashlib
import json
import shutil

import numpy as np
import pytest
import torch

from csil_reference import experiment as engine
from csil_reference import reward_gate as gate
from csil_reference import suite
from scripts import run_csil_reference_gated as gated
from wrappers.fixed_bc_wrapper import environment_spec, make_bc_env

TINY = ['env.max_episode_steps=8', 'train.batch=8', 'agent.bc_feature_dim=6', 'agent.bc_hidden_dim=12',
        'csil.hidden_sizes=[8,8]', 'csil.bottleneck=3', 'csil.stationary_features=8', 'bc.updates=4',
        'bc.snapshots=[2,4]', 'bc.log_every=2', 'bc.checkpoint_every=2', 'eval.episodes=1', 'eval.interval=3',
        'rl.steps=6', 'rl.checkpoint_update=4', 'rl.replay_capacity=16', 'rl.learn_after=1', 'rl.critic_pretrain=2',
        'rl.critic_hidden_dim=8', 'rl.log_every=3', 'rl.checkpoint_every=3', 'rl.freeze_check_every=1']


@pytest.fixture(autouse=True)
def fingerprinted_sources_untouched():
    torch.set_num_threads(1)
    before = {p: hashlib.sha256((engine.ROOT / p).read_bytes()).hexdigest() for p in engine.SOURCES}
    yield
    assert before == {p: hashlib.sha256((engine.ROOT / p).read_bytes()).hexdigest() for p in engine.SOURCES}


def record(true_return, learned_return):
    return dict(true_return=true_return, learned_return=learned_return)


def test_gate_module_is_not_part_of_the_study_fingerprint():
    # Adding the gate must not invalidate existing BC outputs or their resume signatures.
    assert not any('reward_gate' in p or 'gated' in p for p in engine.SOURCES)


def test_agreement_counts_only_pairs_ordered_by_true_return_and_splits_ties():
    experts = [record(10., 5.), record(4., 1.)]
    behaviours = [record(3., 2.), record(6., 5.), record(20., 0.)]
    result = gate.agreement(experts, behaviours)
    # Ordered pairs: (10,3) win, (10,6) tie, (4,3) loss. (4,6), (10,20), (4,20) are not comparable.
    assert result == dict(pairs=3, agreement=pytest.approx(1.5 / 3))
    assert gate.agreement([record(1., 0.)], [record(2., 0.)]) == dict(pairs=0, agreement=None)


@pytest.mark.parametrize('comparisons, expected', [
    ({'state': dict(pairs=20, agreement=.9), 'stochastic': dict(pairs=20, agreement=.7)}, 'passed'),
    ({'state': dict(pairs=20, agreement=.9), 'stochastic': dict(pairs=20, agreement=.69)}, 'failed'),
    ({'state': dict(pairs=3, agreement=1.), 'stochastic': dict(pairs=20, agreement=.9)}, 'inconclusive'),
    ({'state': dict(pairs=0, agreement=None), 'stochastic': dict(pairs=20, agreement=.1)}, 'failed'),
])
def test_decision_fails_on_any_misranking_and_never_passes_without_enough_pairs(comparisons, expected):
    assert gate.decide(comparisons, gate.GateSettings(min_agreement=.7, min_pairs=10)) == expected


def test_gating_compares_matched_action_conventions_and_only_reports_the_mixed_one():
    # Noisy expert actions lose to the BC mode by construction; the same expert states with mode
    # actions do not. Only the matched comparisons may decide the status.
    noisy_expert = [record(4000., 60.)] * 3
    expert_states_mode = [record(4000., 120.)] * 3
    deterministic, stochastic = [record(900., 100.)] * 4, [record(200., 30.)] * 4
    result = gate.compare(noisy_expert, expert_states_mode, deterministic, stochastic)
    assert set(result['comparisons']) == {'state', 'stochastic'}
    assert result['comparisons']['state'] == dict(pairs=12, agreement=1.)
    assert result['comparisons']['stochastic'] == dict(pairs=12, agreement=1.)
    assert result['diagnostics']['action_bias_reference'] == dict(pairs=12, agreement=0.)
    assert gate.decide(result['comparisons'], gate.GateSettings(min_pairs=10)) == 'passed'


def test_episode_record_discounts_from_the_first_step_and_reports_the_pre_termination_tail():
    learned = [1.] * 4 + [-3.] * 2
    row = gate.episode_record(learned, true_return=7., terminated=True, gamma=.5, tail=2)
    assert row['learned_return'] == pytest.approx(sum(v * .5 ** t for t, v in enumerate(learned)))
    assert row['learned_sum'] == pytest.approx(-2.) and row['learned_tail_mean'] == pytest.approx(-3.)
    assert row['length'] == 6 and row['terminated'] and row['true_return'] == 7.
    assert gate.episode_record(learned, 7., False, .5, 2)['learned_tail_mean'] is None


@pytest.mark.parametrize('values', [dict(episodes=0), dict(min_pairs=0), dict(tail=0),
                                    dict(min_agreement=0.), dict(min_agreement=1.5)])
def test_invalid_settings_are_rejected(values):
    with pytest.raises(ValueError):
        gate.GateSettings(**values)


def test_only_refined_arms_survive_a_failed_gate():
    requested = list(suite.RL_CASES)
    assert gate.allowed_cases(dict(passed=True), requested) == requested
    assert gate.allowed_cases(dict(passed=False), requested) == ['refine_aligned']
    assert gate.allowed_cases(dict(passed=False), ['fixed_aligned']) == []


@pytest.fixture(scope='module')
def inputs(tmp_path_factory):
    """Random-action Hopper episodes with true per-step rewards, as in exported Minari NPZ files."""
    root = tmp_path_factory.mktemp('gate_data')
    cfg = engine.configuration(['device=cpu', 'env.max_episode_steps=8'])
    env = make_bc_env(cfg)
    spec = environment_spec(cfg, env)
    episodes = []
    try:
        for ep in range(7):
            x, _ = env.reset(seed=80 + ep)
            rng = np.random.default_rng(ep)
            rows = {k: [] for k in ('obs', 'actions', 'next_obs', 'terminated', 'truncated', 'episode_id', 'rewards')}
            while True:
                action = rng.uniform(-1, 1, size=3).astype('float32')
                following, true, term, trunc, _ = env.step(action)
                values = dict(obs=x.copy(), actions=action, next_obs=following.copy(), terminated=[term],
                              truncated=[trunc], episode_id=ep, rewards=[true])
                for k, v in values.items():
                    rows[k].append(v)
                x = following
                if term or trunc:
                    break
            episodes.append(rows)
    finally:
        env.close()
    paths = {}
    for name, selected in [('train', episodes[:5]), ('holdout', episodes[5:])]:
        p = root / (name + '.npz')
        np.savez_compressed(p, **{k: np.concatenate([np.asarray(ep[k]) for ep in selected]) for k in selected[0]},
            metadata_json=json.dumps(dict(spec, quality='smoke_random', source_dataset='csil_reward_gate_fixture')))
        paths[name] = p
    with np.load(paths['holdout'], allow_pickle=False) as z:
        np.savez_compressed(root / 'no_rewards.npz', **{k: z[k] for k in z.files if k != 'rewards'})
    paths['no_rewards'] = root / 'no_rewards.npz'
    return paths


def arguments(inputs, output, *extra):
    args = ['--output', str(output), '--expert', str(inputs['train']), '--holdout', str(inputs['holdout']),
            '--seeds', '0', '--demo-counts', '5', '--device', 'cpu', '--threads', '1', '--allow-smoke']
    for value in TINY:
        args += ['--set', value]
    return args + list(extra)


@pytest.fixture(scope='module')
def study(inputs, tmp_path_factory):
    output = tmp_path_factory.mktemp('gate_study') / 'study'
    suite.run(suite.parser().parse_args(arguments(inputs, output, '--bc-cases', 'C3')))
    return output


def source(study):
    return suite.path(study, 'bc', 5, 'C3', 0) / 'bc_u4.pt'


SMALL = gate.GateSettings(episodes=1, seed=10000, min_agreement=.7, min_pairs=1, tail=2)


def test_gate_reproduces_the_bc_evaluation_and_writes_a_report(inputs, study, tmp_path):
    output = tmp_path / 'study'
    shutil.copytree(study, output)
    report = gate.run_gate(output, [5], [0], 'C3', 4, inputs['holdout'], SMALL, allow_smoke=True)
    saved = json.loads((output / 'gate' / 'reward_gate.json').read_text())
    assert saved == json.loads(json.dumps(report)) and saved['format'] == gate.FORMAT
    entry = report['sources'][0]
    assert report['passed'] == (entry['status'] == 'passed') and report['statuses'] == {'d5/s0': entry['status']}
    assert set(entry['comparisons']) == {'state', 'stochastic'}
    assert set(entry['diagnostics']) == {'action_bias_reference'}
    assert entry['status'] == gate.decide(entry['comparisons'], SMALL)
    assert len(entry['experts']) == len(entry['experts_bc_mode']) == 2
    assert {len(v) for v in entry['behaviours'].values()} == {1}
    # The state comparison re-scores the held-out expert states with the BC mode action.
    state, actor, reward = engine.load_checkpoint(source(output), 'cpu')
    with np.load(inputs['holdout']) as z:
        for row in entry['experts_bc_mode']:
            mask = z['episode_id'] == row['episode_id']
            obs = torch.as_tensor(z['obs'][mask], dtype=torch.float32)
            with torch.no_grad():
                learned = reward(obs, actor.deterministic(obs)).squeeze(-1).double().numpy()
            gamma = float(state['config']['gamma'])
            assert row['learned_return'] == pytest.approx(float(np.sum(learned * gamma ** np.arange(len(learned)))))
    # Same actor, reset seeds and noise stream as the BC fixed-budget evaluation.
    summary = json.loads((source(output).parent / 'summary.json').read_text())
    row = next(r for r in summary['rows'] if r['budget'] == 4)
    for mode, key in (('deterministic', 'deterministic'), ('stochastic', 'stochastic')):
        assert entry['behaviours'][mode][0]['true_return'] == pytest.approx(row[key]['episodes'][0]['true_return'])
        assert entry['behaviours'][mode][0]['length'] == row[key]['episodes'][0]['length']
    holdout_true = sorted(e['true_return'] for e in entry['experts'])
    with np.load(inputs['holdout']) as z:
        expected = sorted(z['rewards'][z['episode_id'] == ep].sum() for ep in np.unique(z['episode_id']))
    np.testing.assert_allclose(holdout_true, expected, rtol=1e-6)


def test_gate_rejects_holdouts_that_cannot_label_or_were_not_declared(inputs, study):
    with pytest.raises(ValueError, match='true per-step rewards'):
        gate.gate_source(source(study), inputs['no_rewards'], SMALL, allow_smoke=True)
    with pytest.raises(ValueError, match='declared holdout'):
        gate.gate_source(source(study), inputs['train'], SMALL, allow_smoke=True)


def fake_report(passed):
    return dict(passed=passed, statuses={'d5/s0': 'passed' if passed else 'failed'})


def rl_dirs(output):
    return sorted(p.name for p in (output / 'rl' / 'd5').iterdir()) if (output / 'rl' / 'd5').exists() else []


def test_failed_gate_runs_only_the_refined_arm_and_reports_blocking(inputs, study, tmp_path, monkeypatch):
    output = tmp_path / 'study'
    shutil.copytree(study, output)
    monkeypatch.setattr(gated, 'run_gate', lambda *a, **kw: fake_report(False))
    code = gated.main(arguments(inputs, output, '--resume', '--rl-cases', 'fixed_aligned', 'refine_aligned'))
    assert code == gated.BLOCKED and rl_dirs(output) == ['refine_aligned']
    monkeypatch.setattr(gated, 'run_gate', lambda *a, **kw: fake_report(False))
    assert gated.main(arguments(inputs, output, '--resume', '--rl-cases', 'fixed_aligned')) == gated.BLOCKED
    assert rl_dirs(output) == ['refine_aligned']


def test_passed_gate_runs_every_requested_arm(inputs, study, tmp_path, monkeypatch):
    output = tmp_path / 'study'
    shutil.copytree(study, output)
    monkeypatch.setattr(gated, 'run_gate', lambda *a, **kw: fake_report(True))
    assert gated.main(arguments(inputs, output, '--resume', '--rl-cases', 'fixed_aligned', 'refine_aligned')) == 0
    assert rl_dirs(output) == ['fixed_aligned', 'refine_aligned']


def test_gated_entrypoint_runs_the_real_gate_before_rl(inputs, study, tmp_path):
    output = tmp_path / 'study'
    shutil.copytree(study, output)
    code = gated.main(arguments(inputs, output, '--resume', '--rl-cases', 'fixed_aligned',
                                '--gate-episodes', '1', '--gate-min-pairs', '1'))
    report = json.loads((output / 'gate' / 'reward_gate.json').read_text())
    assert (code == 0) == report['passed'] and (rl_dirs(output) == ['fixed_aligned']) == report['passed']


@pytest.mark.parametrize('extra', [('--phase', 'bc'), ('--check-only',)])
def test_gated_entrypoint_refuses_other_phases_and_preflight(inputs, study, tmp_path, extra):
    with pytest.raises(SystemExit):
        gated.main(arguments(inputs, tmp_path / 'unused', *extra))
    assert not (tmp_path / 'unused').exists()
