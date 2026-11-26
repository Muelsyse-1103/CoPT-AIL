"""Lossless, explicitly terminated demonstration transitions (NPZ, no pickle)."""
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Demonstrations:
    arrays: dict
    metadata: dict
    provenance: dict
    _tensor_cache: dict = field(default_factory=dict, init=False, repr=False)

    def __len__(self):
        return len(self.arrays["obs"])

    def sample(self, size, rng, device, probabilities=None):
        indices = (rng.integers(len(self), size=size) if probabilities is None
                   else rng.choice(len(self), size=size, p=probabilities))
        return self.batch(indices, device)

    def batch(self, indices, device):
        # Expert data is sampled on every offline update. Keep one tensor copy per
        # device so CUDA runs pay the host-to-device transfer only once.
        device = torch.device(device)
        cache_key = str(device)
        tensors = self._tensor_cache.get(cache_key)
        if tensors is None:
            tensors = {k: torch.as_tensor(np.ascontiguousarray(self.arrays[k]),
                                         dtype=torch.float32, device=device)
                       for k in ("obs", "actions", "next_obs", "terminated")}
            self._tensor_cache[cache_key] = tensors
        index = torch.as_tensor(indices, dtype=torch.long, device=device)
        return {k: value.index_select(0, index) for k, value in tensors.items()}


class EpochSampler:
    """Shuffled complete passes, retaining partial batches and resumable order."""
    def __init__(self, size, batch_size, rng):
        self.size, self.batch_size, self.rng = size, batch_size, rng
        self.order = None
        self.cursor = 0
        self.completed_epochs = self.samples_processed = 0

    def next_indices(self):
        if self.order is None or self.cursor == self.size:
            self.order = self.rng.permutation(self.size)
            self.cursor = 0
        end = min(self.cursor + self.batch_size, self.size)
        indices = self.order[self.cursor:end]
        self.cursor = end
        self.samples_processed += len(indices)
        if end == self.size:
            self.completed_epochs += 1
        return indices

    def state_dict(self):
        return {"order": None if self.order is None else self.order.tolist(),
                "cursor": self.cursor, "completed_epochs": self.completed_epochs,
                "samples_processed": self.samples_processed}

    def load_state_dict(self, state):
        order = state["order"]
        if order is not None and sorted(order) != list(range(self.size)):
            raise ValueError("Epoch sampler checkpoint does not match the dataset")
        self.order = None if order is None else np.asarray(order, dtype=np.int64)
        self.cursor = int(state["cursor"])
        self.completed_epochs = int(state["completed_epochs"])
        self.samples_processed = int(state["samples_processed"])
        if not 0 <= self.cursor <= self.size:
            raise ValueError("Invalid saved epoch cursor")


def validate_arrays(arrays):
    keys = ("obs", "actions", "next_obs", "terminated", "truncated", "episode_id")
    if any(k not in arrays for k in keys):
        raise ValueError(f"Demonstrations require {keys}; preserve actual next observations.")
    n = len(arrays["obs"])
    if n == 0 or any(len(arrays[k]) != n for k in keys):
        raise ValueError("Empty data or inconsistent transition counts.")
    for key in ("obs", "actions", "next_obs"):
        if arrays[key].ndim != 2 or not np.isfinite(arrays[key]).all():
            raise ValueError(f"{key} must be a finite [transitions, features] array.")
    if arrays["next_obs"].shape != arrays["obs"].shape:
        raise ValueError("obs and next_obs shapes differ.")
    for key in ("terminated", "truncated"):
        if arrays[key].shape != (n, 1) or not np.isin(arrays[key], [0, 1]).all():
            raise ValueError(f"{key} must be binary with shape [N, 1].")
    ids = arrays["episode_id"]
    if ids.shape != (n,) or ids.dtype.kind not in "iu":
        raise ValueError("episode_id must be a one-dimensional integer array.")
    seen = set()
    for start in np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]:
        episode = ids[start].item()
        if episode in seen:
            raise ValueError("Each episode must occupy one contiguous block.")
        seen.add(episode)
        index = np.flatnonzero(ids == episode)
        ends = (arrays["terminated"][index].astype(bool) | arrays["truncated"][index].astype(bool)).reshape(-1)
        if not ends[-1] or ends[:-1].any():
            raise ValueError("Each complete episode must end exactly once; distinguish timeouts.")
        if len(index) > 1 and not np.allclose(arrays["next_obs"][index[:-1]],
                                             arrays["obs"][index[1:]], atol=1e-5):
            raise ValueError("Broken transition continuity within an episode.")
    if "rewards" in arrays and (arrays["rewards"].shape != (n, 1)
                                or not np.isfinite(arrays["rewards"]).all()):
        raise ValueError("Optional rewards must be finite with shape [N, 1].")


def save_demonstrations(path, arrays, metadata):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite demonstrations: {path}")
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    validate_arrays(arrays)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays, metadata_json=json.dumps(metadata, sort_keys=True))


def load_demonstrations(path, env_spec, count=1, seed=0, allow_smoke=False, episode_ids=None):
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files if k != "metadata_json"}
        if "metadata_json" not in archive:
            raise ValueError("Missing environment/data provenance metadata_json.")
        meta = json.loads(str(archive["metadata_json"].item()))
    validate_arrays(arrays)
    for key in ("env_id", "env_kwargs", "max_episode_steps", "obs_dim", "action_low", "action_high"):
        if meta.get(key) != env_spec[key]:
            raise ValueError(f"Demonstration environment mismatch for {key}: "
                             f"{meta.get(key)} != {env_spec[key]}")
    if not allow_smoke and meta.get("quality") == "smoke_random":
        raise ValueError("Random smoke data is not expert data; set demos.allow_smoke=true only for checks.")
    if arrays["obs"].shape[1] != env_spec["obs_dim"]:
        raise ValueError("Demonstration observation dimension mismatch.")
    low, high = np.array(env_spec["action_low"]), np.array(env_spec["action_high"])
    actions = arrays["actions"]
    if actions.shape[1] != len(low) or np.any(actions < low - 1e-6) or np.any(actions > high + 1e-6):
        raise ValueError("Demonstration actions are outside the declared environment space.")
    episodes = np.unique(arrays["episode_id"])
    if episode_ids is not None:
        if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in episode_ids):
            raise ValueError("episode_ids must contain integer trajectory IDs.")
        chosen = np.asarray(episode_ids, dtype=np.int64)
        if len(chosen) == 0 or len(np.unique(chosen)) != len(chosen):
            raise ValueError("episode_ids must contain distinct trajectory IDs.")
        if len(chosen) != count:
            raise ValueError("demos.count must equal the number of explicit episode_ids.")
        missing = sorted(set(chosen.tolist()) - set(episodes.tolist()))
        if missing:
            raise ValueError(f"Requested trajectory IDs are unavailable: {missing}.")
    else:
        if count < 1 or count > len(episodes):
            raise ValueError(f"Requested {count} complete trajectories, available {len(episodes)}.")
        chosen = np.random.default_rng(seed).permutation(episodes)[:count]
    indices = np.concatenate([np.flatnonzero(arrays["episode_id"] == i) for i in chosen])
    selected = {k: v[indices] for k, v in arrays.items()}
    provenance = {"path": str(path.resolve()), "sha256": file_sha256(path),
                  "episode_ids": chosen.tolist(), "selection_seed": seed,
                  "transitions": len(indices), "quality": meta.get("quality", "unspecified")}
    # Keep legacy seeded provenance byte-for-byte compatible with old checkpoints.
    if episode_ids is not None:
        provenance["selection_mode"] = "explicit_ids"
    return Demonstrations(selected, meta, provenance)
