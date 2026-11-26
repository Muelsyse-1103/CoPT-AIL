import pickle
import zipfile

import h5py
import numpy as np
import pytest
import torch

from scripts.evaluate_bc_reward_correlation import (
    correlation, load_preference_dataset, load_segments, score_preference_pairs,
    score_segments, summarize,
)


class ActionReward(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)

    def forward(self, obs, actions):
        return actions[:, :1] + self.anchor


def segment(actions, rewards):
    n = len(rewards)
    return {"observations": np.zeros((n, 2), dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.float32).reshape(n, 1),
            "rewards": np.asarray(rewards, dtype=np.float32)}


def test_scores_undiscounted_sums_and_never_uses_true_reward_as_input():
    spec = {"obs_dim": 2, "action_low": [-1.], "action_high": [1.]}
    samples = [segment([.2, .4], [2., 3.]), segment([-.1], [1.])]
    reward = ActionReward()
    before = score_segments(samples, reward, spec, batch_size=1)
    assert before[0]["length"] == 2
    assert before[0]["true_return"] == 5.
    assert before[0]["predicted_return"] == pytest.approx(.6)
    assert before[0]["true_prefix_return"] is None
    assert before[1]["predicted_return"] == pytest.approx(-.1)
    samples[0]["rewards"][:] = -100.
    after = score_segments(samples, reward, spec, batch_size=2)
    assert [r["predicted_return"] for r in before] == pytest.approx(
        [r["predicted_return"] for r in after])
    assert before[0]["true_return"] != after[0]["true_return"]


def test_bins_and_correlation_with_variable_length_segments():
    rows = [{"length": n, "true_return": x, "predicted_return": y,
             "true_reward_per_step": x / n, "predicted_reward_per_step": y / n,
             "true_prefix_return": x if n >= 2 else None,
             "predicted_prefix_return": y if n >= 2 else None}
            for n, x, y in [(2, 10., 1.), (1, 1200., 2.), (3, 2200., 3.),
                            (1, 3200., 4.), (5, 4200., 5.)]]
    result = summarize(rows)
    assert result["segments"] == 5
    assert result["transitions"] == 12
    assert list(result["return_bins"].values()) == [1, 1, 1, 1, 1, 0]
    assert result["return_correlation"]["spearman"] == pytest.approx(1.)
    assert result["equal_length_prefix"]["segments"] == 3
    assert correlation([1, 1], [1, 2]) == {"pearson": None, "spearman": None}


def test_zip_selects_full_pickle_and_rejects_unsafe_globals(tmp_path):
    full = [segment([.2], [3.])]
    path = tmp_path / "data.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("walker/replay.pkl", pickle.dumps(full))
        archive.writestr("walker/replay_return_lt1000.pkl", pickle.dumps(full))
    loaded, member = load_segments(path)
    assert member == "walker/replay.pkl"
    np.testing.assert_array_equal(loaded[0]["actions"], full[0]["actions"])

    class Unsafe:
        def __reduce__(self):
            return eval, ("1 + 1",)

    unsafe = tmp_path / "unsafe.pkl"
    unsafe.write_bytes(pickle.dumps([Unsafe()]))
    with pytest.raises(pickle.UnpicklingError, match="Unsupported pickle global"):
        load_segments(unsafe)


def test_rejects_mismatched_shapes_and_actions_outside_bounds():
    spec = {"obs_dim": 2, "action_low": [-1.], "action_high": [1.]}
    malformed = segment([0., 0.], [1., 2.])
    malformed["actions"] = malformed["actions"][:1]
    with pytest.raises(ValueError, match="shapes"):
        score_segments([malformed], ActionReward(), spec, 2)
    with pytest.raises(ValueError, match="outside"):
        score_segments([segment([1.2], [1.])], ActionReward(), spec, 2)


def test_preference_transformer_npz_scores_pair_margin_without_fake_rewards(tmp_path):
    path = tmp_path / "num500_human_train.npz"
    np.savez(path,
             obs_1=np.zeros((2, 3, 2), dtype=np.float32),
             obs_2=np.zeros((2, 3, 2), dtype=np.float32),
             action_1=np.array([[[.1], [.1], [.1]], [[.8], [.8], [.8]]], dtype=np.float32),
             action_2=np.array([[[.4], [.4], [.4]], [[.2], [.2], [.2]]], dtype=np.float32),
             label=np.array([1., 0.], dtype=np.float32))
    data = load_preference_dataset(path)
    rows, summary = score_preference_pairs(data, ActionReward(),
                                           {"obs_dim": 2, "action_low": [-1.], "action_high": [1.]}, 2)
    assert len(rows) == 2 and summary["preference_accuracy"] == 1.
    assert summary["preference_correlation"]["pearson"] == pytest.approx(1.)
    with pytest.raises(ValueError, match="no true rewards"):
        load_segments(path)


def test_preference_human_ties_are_excluded_from_accuracy(tmp_path):
    path = tmp_path / "human_eval.npz"
    np.savez(path, obs_1=np.zeros((3, 2, 2)), obs_2=np.zeros((3, 2, 2)),
             action_1=np.zeros((3, 2, 1)),
             action_2=np.array([[[.5], [.5]], [[-.5], [-.5]], [[.5], [.5]]]),
             label=np.array([1., 0., .5]))
    data = load_preference_dataset(path)
    rows, summary = score_preference_pairs(data, ActionReward(),
                                           {"obs_dim": 2, "action_low": [-1.], "action_high": [1.]}, 2)
    assert len(rows) == 3 and rows[-1]["label_segment2"] == .5
    assert summary["labeled_pairs"] == 2 and summary["human_ties"] == 1
    assert summary["preference_accuracy"] == 1.


def test_d4rl_hdf5_splits_flat_arrays_at_terminals_and_timeouts(tmp_path):
    path = tmp_path / "hopper-medium-replay-v2.hdf5"
    with h5py.File(path, "w") as archive:
        archive.create_dataset("observations", data=np.arange(10, dtype=np.float32).reshape(5, 2))
        archive.create_dataset("actions", data=np.zeros((5, 1), dtype=np.float32))
        archive.create_dataset("rewards", data=np.array([1., 2., 3., 4., 5.]))
        archive.create_dataset("terminals", data=np.array([0, 1, 0, 0, 0]))
        archive.create_dataset("timeouts", data=np.array([0, 0, 0, 0, 1]))
    segments, member = load_segments(path)
    assert member is None
    assert [len(item["rewards"]) for item in segments] == [2, 3]
    assert [float(item["rewards"].sum()) for item in segments] == [3., 12.]


def test_d4rl_keeps_unterminated_tail_and_rejects_silent_truncation(tmp_path):
    path = tmp_path / "tail.pkl"
    data = {"observations": np.zeros((3, 2)), "actions": np.zeros((3, 1)),
            "rewards": np.array([1., 2., 3.]), "terminals": np.array([0, 1, 0])}
    path.write_bytes(pickle.dumps(data))
    loaded, _ = load_segments(path)
    assert [len(item["rewards"]) for item in loaded] == [2, 1]
    data["observations"] = np.zeros((4, 2))
    path.write_bytes(pickle.dumps(data))
    with pytest.raises(ValueError, match="lengths differ"):
        load_segments(path)
    data["observations"] = np.zeros((3, 2))
    data["terminals"] = np.array([0, np.nan, 0])
    path.write_bytes(pickle.dumps(data))
    with pytest.raises(ValueError, match="binary"):
        load_segments(path)


@pytest.mark.parametrize("n,t", [(0, 2), (2, 0)])
def test_preference_rejects_empty_arrays(tmp_path, n, t):
    path = tmp_path / "empty.npz"
    np.savez(path, obs_1=np.zeros((n, t, 2)), obs_2=np.zeros((n, t, 2)),
             action_1=np.zeros((n, t, 1)), action_2=np.zeros((n, t, 1)), label=np.zeros(n))
    with pytest.raises(ValueError, match="nonempty"):
        load_preference_dataset(path)


def test_preference_model_ties_receive_half_credit_and_human_only_ties_are_reported(tmp_path):
    path = tmp_path / "ties.npz"
    arrays = dict(obs_1=np.zeros((2, 2, 2)), obs_2=np.zeros((2, 2, 2)),
                  action_1=np.zeros((2, 2, 1)), action_2=np.zeros((2, 2, 1)))
    spec = {"obs_dim": 2, "action_low": [-1.], "action_high": [1.]}
    np.savez(path, **arrays, label=np.array([0., 1.]))
    _, summary = score_preference_pairs(load_preference_dataset(path), ActionReward(), spec, 2)
    assert summary["preference_accuracy"] == .5
    assert summary["model_tie_rate"] == 1.
    np.savez(path, **arrays, label=np.array([.5, .5]))
    rows, summary = score_preference_pairs(load_preference_dataset(path), ActionReward(), spec, 2)
    assert len(rows) == 2 and summary["human_ties"] == 2
    assert summary["preference_accuracy"] is None


def test_nonfinite_predicted_preference_rewards_fail_instead_of_entering_selection(tmp_path):
    path = tmp_path / "pairs.npz"
    np.savez(path, obs_1=np.zeros((2, 2, 2)), obs_2=np.zeros((2, 2, 2)),
             action_1=np.zeros((2, 2, 1)), action_2=np.ones((2, 2, 1)), label=np.array([0., 1.]))
    reward = ActionReward()
    with torch.no_grad():
        reward.anchor.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="Nonfinite BC reward"):
        score_preference_pairs(load_preference_dataset(path), reward,
                               {"obs_dim": 2, "action_low": [-1.], "action_high": [1.]}, 2)
