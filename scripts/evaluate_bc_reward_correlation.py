"""Score D4RL trajectory segments with a frozen native CoPT BC reward."""
import argparse
import csv
import json
from pathlib import Path
import pickle
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
from scipy.stats import spearmanr
import torch

from dataset.bc_dataset import file_digest
from train_fixed_bc import FORMAT, load_bc
from wrappers.fixed_bc_wrapper import assert_frozen, freeze_bc_reward, module_digest


class NumpyUnpickler(pickle.Unpickler):
    """Accept the NumPy arrays in the supplied D4RL pickle, not arbitrary classes."""

    ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy._core.numeric", "_frombuffer"),
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"Unsupported pickle global: {module}.{name}")
        return super().find_class(module, name)


def _field(mapping, names):
    for name in names:
        if name in mapping:
            return mapping[name]
    return None


def _mapping_segments(mapping):
    """Convert common D4RL/PbRL array layouts to a list of trajectory maps.

    Preference Transformer exports are commonly either a list of segment maps,
    a map with ``[N, T, ...]`` arrays, or a map with ``[N, 2, T, ...]`` pair
    arrays.  This adapter deliberately keeps only observations, actions and
    environment rewards; preference labels are metadata and are not used as
    reward targets.
    """
    if not isinstance(mapping, dict):
        return None
    observations = _field(mapping, ("observations", "observation", "obs", "states"))
    actions = _field(mapping, ("actions", "action"))
    rewards = _field(mapping, ("rewards", "reward", "true_rewards"))
    if observations is None or actions is None or rewards is None:
        return None
    observations = np.asarray(observations)
    actions = np.asarray(actions)
    rewards = np.asarray(rewards)
    if observations.ndim == 2:
        if actions.ndim != 2 or rewards.ndim != 1:
            raise ValueError("Flat D4RL arrays must have obs/actions rank 2 and rewards rank 1")
        if len(observations) != len(rewards) or len(actions) != len(rewards):
            raise ValueError("Flat D4RL observation/action/reward lengths differ")
        terminals = _field(mapping, ("terminals", "dones", "done"))
        timeouts = _field(mapping, ("timeouts", "truncated", "truncations"))
        if terminals is None and timeouts is None:
            return [{"observations": observations, "actions": actions, "rewards": rewards}]
        boundary = np.zeros(len(rewards), dtype=bool)
        for values in (terminals, timeouts):
            if values is not None:
                flags = np.asarray(values).reshape(-1)
                if len(flags) != len(rewards) or not np.isin(flags, [0, 1]).all():
                    raise ValueError("D4RL terminal flags must have one binary value per reward")
                boundary |= flags.astype(bool)
        ends = np.flatnonzero(boundary)
        if len(rewards) and (not len(ends) or ends[-1] != len(rewards) - 1):
            ends = np.r_[ends, len(rewards) - 1]
        starts = np.r_[0, ends[:-1] + 1]
        return [{"observations": observations[start:end + 1],
                 "actions": actions[start:end + 1],
                 "rewards": rewards[start:end + 1]}
                for start, end in zip(starts, ends)]
    if observations.ndim not in (3, 4) or actions.ndim != observations.ndim:
        raise ValueError("Segment arrays must have rank 3 or pair rank 4")
    if observations.shape[:-1] != actions.shape[:-1]:
        raise ValueError("Observation and action segment layouts differ")
    if observations.ndim == 3:
        if rewards.ndim != 2 or rewards.shape[:2] != observations.shape[:2]:
            raise ValueError("Segment rewards must have shape [N, T]")
        return [{"observations": observations[index], "actions": actions[index],
                 "rewards": rewards[index]} for index in range(observations.shape[0])]
    if rewards.ndim != 3 or rewards.shape[:3] != observations.shape[:3]:
        raise ValueError("Preference pair rewards must have shape [N, 2, T]")
    return [{"observations": observations[index, side], "actions": actions[index, side],
             "rewards": rewards[index, side]}
            for index in range(observations.shape[0]) for side in range(observations.shape[1])]


def normalize_segments(value):
    """Normalize D4RL and preference-pair pickle payloads to trajectory maps."""
    direct = _mapping_segments(value) if isinstance(value, dict) else None
    if direct is not None:
        return direct
    if isinstance(value, dict):
        for key in ("segments", "trajectories", "episodes", "data", "queries", "pairs"):
            if key in value:
                return normalize_segments(value[key])
        # A pair may be stored as two named segment objects.
        pair_keys = (("segment_1", "segment_2"), ("segment1", "segment2"),
                     ("left", "right"), ("traj_a", "traj_b"))
        for left, right in pair_keys:
            if left in value and right in value:
                return normalize_segments([value[left], value[right]])
        raise ValueError("Could not find observations/actions/rewards in dataset mapping")
    if isinstance(value, (list, tuple)):
        segments = []
        for index, item in enumerate(value):
            mapped = _mapping_segments(item) if isinstance(item, dict) else None
            if mapped is not None:
                segments.extend(mapped)
                continue
            if isinstance(item, dict):
                try:
                    segments.extend(normalize_segments(item))
                except ValueError as exc:
                    raise ValueError(f"Unsupported preference item at index {index}: {exc}") from exc
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                segments.extend(normalize_segments(list(item)))
            else:
                raise ValueError(f"Unsupported dataset item at index {index}")
        return segments
    raise ValueError("Expected a list or mapping of D4RL/PbRL trajectory segments")


def load_segments(path, member=None):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            candidates = [name for name in archive.namelist()
                          if name.endswith(".pkl") and "_return_" not in name]
            if member is None:
                if len(candidates) != 1:
                    raise ValueError(f"Specify --member; full-dataset candidates: {candidates}")
                member = candidates[0]
            if member not in archive.namelist() or not member.endswith(".pkl"):
                raise ValueError(f"No pickle member named {member}")
            with archive.open(member) as stream:
                segments = NumpyUnpickler(stream).load()
    elif path.suffix.lower() == ".pkl":
        if member is not None:
            raise ValueError("--member is only valid for ZIP input")
        with path.open("rb") as stream:
            segments = NumpyUnpickler(stream).load()
    elif path.suffix.lower() in (".hdf5", ".h5"):
        if member is not None:
            raise ValueError("--member is only valid for ZIP input")
        try:
            import h5py
        except ImportError as exc:
            raise ImportError("D4RL HDF5 evaluation requires h5py") from exc
        with h5py.File(path, "r") as archive:
            keys = ("observations", "actions", "rewards", "terminals", "timeouts")
            segments = {key: archive[key][()] for key in keys if key in archive}
        if not {"observations", "actions", "rewards"} <= segments.keys():
            raise ValueError("D4RL HDF5 requires observations, actions and rewards")
    elif path.suffix.lower() == ".npz":
        if member is not None:
            raise ValueError("--member is only valid for ZIP input")
        with np.load(path, allow_pickle=False) as archive:
            required = ("obs_1", "obs_2", "action_1", "action_2", "label")
            if any(key not in archive for key in required):
                raise ValueError("Preference NPZ requires obs_1, obs_2, action_1, action_2 and label")
            # A preference NPZ has no environment rewards.  Keep this error
            # explicit instead of silently treating labels as rewards.
            raise ValueError("Preference NPZ contains pair labels but no true rewards; use --preference-dataset")
    else:
        raise ValueError("--dataset must be a .zip, .pkl, .hdf5 or .h5 file")
    segments = normalize_segments(segments)
    if not segments:
        raise ValueError("Expected a nonempty list of D4RL trajectory segments")
    validate_segments(segments)
    return segments, member


def load_preference_dataset(path):
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError("--preference-dataset must be a preference-transformer .npz")
    with np.load(path, allow_pickle=False) as archive:
        required = ("obs_1", "obs_2", "action_1", "action_2", "label")
        if any(key not in archive for key in required):
            raise ValueError("Preference NPZ requires obs_1, obs_2, action_1, action_2 and label")
        data = {key: np.asarray(archive[key]) for key in required}
    if data["obs_1"].ndim != 3 or data["obs_2"].shape != data["obs_1"].shape:
        raise ValueError("Preference observations must have shape [N, T, obs_dim]")
    if data["action_1"].ndim != 3 or data["action_2"].shape != data["action_1"].shape:
        raise ValueError("Preference actions must have shape [N, T, action_dim]")
    if data["action_1"].shape[:2] != data["obs_1"].shape[:2] or data["label"].ndim != 1:
        raise ValueError("Preference pair array lengths do not match")
    if any(size < 1 for size in data["obs_1"].shape + data["action_1"].shape):
        raise ValueError("Preference arrays must contain nonempty pairs and segments")
    labels = data["label"].reshape(-1)
    if len(labels) != len(data["obs_1"]) or not np.isfinite(labels).all() or not np.isin(labels, [0, .5, 1]).all():
        raise ValueError("Preference labels must be finite values in {0, 0.5, 1}")
    if not all(np.isfinite(data[key]).all() for key in required[:4]):
        raise ValueError("Preference arrays contain nonfinite values")
    return data


def exclude_holdout_segments(selection, holdout):
    """Remove selection pairs sharing an entire state/action segment with holdout.

    Match model-visible float32 inputs, regardless of pair order or label.
    This does not establish independence of trajectories or overlapping windows.
    """
    import hashlib

    def segment_key(data, side, index):
        digest = hashlib.sha256()
        for prefix in ('obs', 'action'):
            value = np.ascontiguousarray(data[f'{prefix}_{side}'][index], dtype='<f4')
            digest.update(str(value.shape).encode('ascii'))
            digest.update(value.tobytes())
        return digest.digest()

    reserved = {segment_key(holdout, side, i)
                for side in (1, 2) for i in range(len(holdout['label']))}
    removed = [i for i in range(len(selection['label']))
               if any(segment_key(selection, side, i) in reserved for side in (1, 2))]
    keep = np.ones(len(selection['label']), dtype=bool)
    keep[removed] = False
    return ({key: value[keep] for key, value in selection.items()},
            {'rule': 'exclude pairs sharing an exact float32 state/action segment with holdout',
             'original_pairs': len(keep), 'removed_pairs': len(removed),
             'removed_source_indices': removed, 'kept_source_indices': np.flatnonzero(keep).tolist(),
             'trajectory_independence_verified': False})


def action_bounds(spec):
    low = np.asarray(spec["action_low"], dtype=np.float32)
    high = np.asarray(spec["action_high"], dtype=np.float32)
    if (low.ndim != 1 or not len(low) or high.shape != low.shape
            or not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(high <= low)):
        raise ValueError("Invalid checkpoint action bounds")
    return low, high


def validate_preference_spec(data, spec):
    low, high = action_bounds(spec)
    if data["obs_1"].shape[-1] != spec["obs_dim"] or data["action_1"].shape[-1] != len(low):
        raise ValueError("Preference dataset dimensions do not match checkpoint")
    for key in ("action_1", "action_2"):
        if np.any(data[key] < low - 1e-5) or np.any(data[key] > high + 1e-5):
            raise ValueError(f"{key} contains actions outside checkpoint bounds")


def score_preference_pairs(data, reward, spec, batch_size):
    if batch_size < 1:
        raise ValueError("batch-size must be positive")
    validate_preference_spec(data, spec)
    low, high = action_bounds(spec)
    device = next(reward.parameters()).device

    def score(obs, actions):
        unit = np.clip(2 * (actions - low) / (high - low) - 1, -1, 1).astype(np.float32)
        values = []
        with torch.inference_mode():
            flat_obs, flat_actions = obs.reshape(-1, obs.shape[-1]), unit.reshape(-1, unit.shape[-1])
            for start in range(0, len(flat_obs), batch_size):
                result = reward(torch.as_tensor(flat_obs[start:start + batch_size],
                                               dtype=torch.float32, device=device),
                                torch.as_tensor(flat_actions[start:start + batch_size], device=device))
                values.append(result.reshape(-1).cpu().numpy())
        result = np.concatenate(values).astype(np.float64).reshape(len(obs), obs.shape[1]).sum(axis=1)
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite BC reward in preference pairs")
        return result

    first = score(data["obs_1"], data["action_1"])
    second = score(data["obs_2"], data["action_2"])
    labels = data["label"].astype(np.float64)
    margins = second - first  # repository labels use 1 for segment 2 preferred
    labeled = labels != .5
    predicted = (margins > 0).astype(np.float64)
    ties = margins == 0
    accuracy = (float(np.mean((predicted[labeled] == labels[labeled]) & ~ties[labeled])
                      + .5 * np.mean(ties[labeled])) if np.any(labeled) else None)
    rows = [{"pair_id": int(i), "label_segment2": float(labels[i]),
             "predicted_return_1": float(first[i]), "predicted_return_2": float(second[i]),
             "predicted_margin_2_minus_1": float(margins[i]), "tie": bool(ties[i])}
            for i in range(len(labels))]
    return rows, {"pairs": len(rows), "labeled_pairs": int(np.sum(labeled)),
                  "human_ties": int(np.sum(~labeled)), "segment_length": int(data["obs_1"].shape[1]),
                  "preference_accuracy": accuracy,
                  "model_tie_rate": float(np.mean(ties[labeled])) if np.any(labeled) else None,
                  "preference_correlation": correlation(labels[labeled], margins[labeled])}


def load_native_reward(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") in ('copt-csil-bc-v1', 'copt-csil-bc-v2'):
        from scripts.csil_experiment import load_checkpoint
        state, _, reward = load_checkpoint(path, device)
        return state, reward
    if state.get("format") != FORMAT:
        raise ValueError("Expected a native CoPT bc.pt checkpoint")
    spec = state["spec"]
    cfg = OmegaConf.create(state["config"])
    cfg.device = device
    cfg.checkpoint = str(Path(path).resolve())
    # Share the production loader: preprocessing buffers, architecture,
    # distribution metadata and the recorded actor digest are all checked.
    agent, state = load_bc(cfg, spec)
    expected_scale = 1 / len(spec["action_low"]) if cfg.reward.per_action_dim else 1.
    if state["reward_scale"] != expected_scale:
        raise ValueError("BC reward scale differs from checkpoint configuration")
    agent.train(False)
    reward = freeze_bc_reward(agent.actor, bool(cfg.reward.per_action_dim))
    return state, reward


def segment_arrays(segment, index, spec=None):
    if not isinstance(segment, dict) or not {"observations", "actions", "rewards"} <= segment.keys():
        raise ValueError(f"Segment {index} lacks observations, actions, or rewards")
    obs = np.asarray(segment["observations"], dtype=np.float32)
    actions = np.asarray(segment["actions"], dtype=np.float32)
    true_rewards = np.asarray(segment["rewards"], dtype=np.float64).reshape(-1)
    length = len(true_rewards)
    if (length == 0 or obs.ndim != 2 or actions.ndim != 2
            or len(obs) != length or len(actions) != length
            or obs.shape[1] < 1 or actions.shape[1] < 1):
        raise ValueError(f"Segment {index} has inconsistent observation/action/reward shapes")
    if not (np.isfinite(obs).all() and np.isfinite(actions).all() and np.isfinite(true_rewards).all()):
        raise ValueError(f"Segment {index} contains nonfinite values")
    if spec is not None:
        low, high = action_bounds(spec)
        if obs.shape[1] != spec["obs_dim"] or actions.shape[1] != len(low):
            raise ValueError(f"Segment {index} has inconsistent observation/action/reward shapes")
        if np.any(actions < low - 1e-5) or np.any(actions > high + 1e-5):
            raise ValueError(f"Segment {index} has actions outside checkpoint bounds")
    return obs, actions, true_rewards


def validate_segments(segments, spec=None):
    for index, segment in enumerate(segments):
        segment_arrays(segment, index, spec)


def score_segments(segments, reward, spec, batch_size, window_length=100):
    if batch_size < 1 or window_length < 1:
        raise ValueError("batch-size and window-length must be positive")
    low, high = action_bounds(spec)
    device = next(reward.parameters()).device
    rows = []
    with torch.inference_mode():
        for index, segment in enumerate(segments):
            obs, actions, true_rewards = segment_arrays(segment, index, spec)
            length = len(true_rewards)
            unit_actions = np.clip(2 * (actions - low) / (high - low) - 1, -1, 1)
            predicted = []
            for start in range(0, length, batch_size):
                states = torch.as_tensor(obs[start:start + batch_size], device=device)
                acts = torch.as_tensor(unit_actions[start:start + batch_size], device=device)
                values = reward(states, acts).reshape(-1).cpu().numpy()
                if not np.isfinite(values).all():
                    raise FloatingPointError(f"Nonfinite BC reward in segment {index}")
                predicted.append(values)
            learned = np.concatenate(predicted).astype(np.float64)
            rows.append({"segment_id": index, "length": length,
                         "true_return": float(true_rewards.sum()),
                         "predicted_return": float(learned.sum()),
                         "true_reward_per_step": float(true_rewards.mean()),
                         "predicted_reward_per_step": float(learned.mean()),
                         "true_prefix_return": float(true_rewards[:window_length].sum()) if length >= window_length else None,
                         "predicted_prefix_return": float(learned[:window_length].sum()) if length >= window_length else None})
    return rows


def correlation(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Correlation inputs must be aligned finite arrays")
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"pearson": None, "spearman": None}
    return {"pearson": float(np.corrcoef(x, y)[0, 1]),
            "spearman": float(spearmanr(x, y).statistic)}


BIN_EDGES = (-np.inf, 1000, 2000, 3000, 4000, 5000, np.inf)
BIN_LABELS = ("< 1000", "1000-2000", "2000-3000", "3000-4000", "4000-5000", ">= 5000")
BIN_COLORS = ("#4477AA", "#EE9933", "#228833", "#CC6677", "#AA3377", "#555555")


def summarize(rows):
    actual = np.asarray([row["true_return"] for row in rows])
    predicted = np.asarray([row["predicted_return"] for row in rows])
    mean_actual = np.asarray([row["true_reward_per_step"] for row in rows])
    mean_predicted = np.asarray([row["predicted_reward_per_step"] for row in rows])
    complete = [row for row in rows if row["true_prefix_return"] is not None]
    counts = np.histogram(actual, bins=BIN_EDGES)[0]
    return {"segments": len(rows), "transitions": sum(row["length"] for row in rows),
            "return_correlation": correlation(actual, predicted),
            "per_step_correlation": correlation(mean_actual, mean_predicted),
            "equal_length_prefix": {"segments": len(complete),
                "correlation": correlation([row["true_prefix_return"] for row in complete],
                                           [row["predicted_prefix_return"] for row in complete])},
            "return_bins": {label: int(count) for label, count in zip(BIN_LABELS, counts)}}


def plot_scatter(rows, summary, label, output, x_key="true_return", y_key="predicted_return",
                 correlation_key="return_correlation", x_label="True D4RL reward sum",
                 y_label="Predicted BC reward sum"):
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 14, "axes.labelsize": 12})
    fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
    rows = [row for row in rows if row[x_key] is not None]
    bins = np.asarray([row["true_return"] for row in rows])
    actual = np.asarray([row[x_key] for row in rows])
    predicted = np.asarray([row[y_key] for row in rows])
    for i, (bin_label, color) in enumerate(zip(BIN_LABELS, BIN_COLORS)):
        mask = (bins >= BIN_EDGES[i]) & (bins < BIN_EDGES[i + 1])
        if mask.any():
            ax.scatter(actual[mask], predicted[mask], s=24, alpha=.65,
                       color=color, edgecolors="none",
                       label=f"{bin_label} (n={mask.sum()})")
    metric = summary[correlation_key]
    pearson = metric["pearson"]
    r_text = "undefined" if pearson is None else f"{pearson:.3f}"
    ax.set_title(f"{label}\nAll segments (n={len(rows)}, Pearson r={r_text})")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(alpha=.25, linestyle="--")
    ax.legend(frameon=True, fontsize=10, loc="best")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run(args):
    if (args.dataset is None) == (args.preference_dataset is None):
        raise ValueError("Provide exactly one of --dataset or --preference-dataset")
    if args.preference_dataset is not None and args.member is not None:
        raise ValueError("--member is only valid for ZIP input")
    if args.batch_size < 1 or args.threads < 1 or args.window_length < 1:
        raise ValueError("batch-size, threads and window-length must be positive")
    torch.set_num_threads(args.threads)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device)
    checkpoints = {}
    for item in args.checkpoint:
        if "=" not in item:
            raise ValueError("Use --checkpoint label=/path/to/bc.pt")
        label, path = item.split("=", 1)
        if not label or not all(c.isalnum() or c in "-_" for c in label) or label in checkpoints:
            raise ValueError("Checkpoint labels must be unique simple names")
        checkpoints[label] = Path(path).resolve()
    if not checkpoints:
        raise ValueError("Provide at least one checkpoint")
    if args.output.exists():
        raise FileExistsError(f"Use a new output directory: {args.output}")
    if args.preference_dataset:
        preference = load_preference_dataset(args.preference_dataset)
        segments, member = None, None
        dataset_path = args.preference_dataset
    else:
        segments, member = load_segments(args.dataset, args.member)
        preference, dataset_path = None, args.dataset
    models = {label: load_native_reward(path, device) for label, path in checkpoints.items()}
    for state, _ in models.values():
        if preference is not None:
            validate_preference_spec(preference, state["spec"])
        else:
            validate_segments(segments, state["spec"])
    args.output.mkdir(parents=True)
    manifest = {"dataset": str(dataset_path.resolve()), "dataset_sha256": file_digest(dataset_path),
                "dataset_member": member, "dataset_segments": len(segments) if segments is not None else None,
                "dataset_pairs": len(preference["label"]) if preference is not None else None,
                "score": ("frozen native CoPT BC log density * checkpoint reward_scale; pairwise preference margin"
                          if preference is not None else
                          "frozen native CoPT BC log density * checkpoint reward_scale; undiscounted segment sum"),
                "device": device, "batch_size": args.batch_size,
                "window_length": args.window_length, "checkpoints": {}}
    for label, (state, reward) in models.items():
        spec = state["spec"]
        digest = module_digest(reward)
        assert_frozen(reward, digest, state["reward_scale"])
        if preference is not None:
            rows, summary = score_preference_pairs(preference, reward, spec, args.batch_size)
        else:
            rows = score_segments(segments, reward, spec, args.batch_size, args.window_length)
            summary = summarize(rows)
            summary["equal_length_prefix"]["steps"] = args.window_length
        summary["checkpoint"] = {"path": str(checkpoints[label]),
                                 "sha256": file_digest(checkpoints[label]),
                                 "source_env": spec["env_id"],
                                 "training_quality": state["pretraining"]["provenance"]["quality"],
                                 "training_updates": state["pretraining"]["updates"],
                                 "reward_scale": state["reward_scale"],
                                 "reward_digest": digest, "frozen": True}
        target = args.output / label
        target.mkdir()
        filename = "pairs.csv" if preference is not None else "segments.csv"
        with (target / filename).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (target / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
        if preference is None:
            plot_scatter(rows, summary, label, target / "scatter.png")
            plot_scatter(rows, summary, label, target / "scatter_per_step.png",
                         x_key="true_reward_per_step", y_key="predicted_reward_per_step",
                         correlation_key="per_step_correlation", x_label="True D4RL reward / step",
                         y_label="Predicted BC reward / step")
            plot_scatter(rows, {"prefix": summary["equal_length_prefix"]["correlation"]}, label,
                         target / "scatter_prefix.png", x_key="true_prefix_return",
                         y_key="predicted_prefix_return", correlation_key="prefix",
                         x_label=f"True D4RL reward, first {args.window_length} steps",
                         y_label=f"Predicted BC reward, first {args.window_length} steps")
        manifest["checkpoints"][label] = summary["checkpoint"]
        if preference is None:
            print(f"{label}: n={len(rows)}, Pearson={summary['return_correlation']['pearson']}, "
                  f"Spearman={summary['return_correlation']['spearman']}", flush=True)
        else:
            print(f"{label}: pairs={len(rows)}, preference_accuracy={summary['preference_accuracy']}, "
                  f"Pearson={summary['preference_correlation']['pearson']}", flush=True)
    (args.output / "protocol.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="D4RL segment pickle, ZIP or HDF5")
    parser.add_argument("--preference-dataset", type=Path,
                        help="inverse-preference-learning preference-transformer .npz")
    parser.add_argument("--member", help="Full-dataset pickle path inside ZIP, if ambiguous")
    parser.add_argument("--checkpoint", action="append", required=True, help="label=/path/to/native/bc.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--window-length", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    parsed = parser.parse_args()
    if (parsed.dataset is None) == (parsed.preference_dataset is None):
        parser.error("provide exactly one of --dataset or --preference-dataset")
    run(parsed)


if __name__ == "__main__":
    main()
