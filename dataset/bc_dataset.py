"""One-trajectory BC data, with explicit environment and episode provenance.

Only observations/actions enter the learner. This module has no dependency on
the retired fixed_reward implementation or its preprocessing/checkpoints.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_bc_dataset(path, spec, count=1, seed=0, allow_smoke=False):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing matching expert NPZ: {path}')
    with np.load(path, allow_pickle=False) as archive:
        required = ('obs', 'actions', 'next_obs', 'terminated', 'truncated',
                    'episode_id', 'metadata_json')
        if any(key not in archive for key in required):
            raise ValueError(f'Data requires {required}')
        arrays = {key: archive[key] for key in required if key != 'metadata_json'}
        metadata = json.loads(str(archive['metadata_json'].item()))
    for key, value in spec.items():
        if metadata.get(key) != value:
            raise ValueError(f'Demonstration environment mismatch: {key}')
    if metadata.get('quality') == 'smoke_random' and not allow_smoke:
        raise ValueError('Random smoke trajectories are not expert demonstrations')
    obs, actions, successors = (arrays[k] for k in ('obs', 'actions', 'next_obs'))
    n = len(obs)
    if not n or obs.shape != (n, spec['obs_dim']) or successors.shape != obs.shape:
        raise ValueError('Invalid observation or successor shape')
    low, high = np.asarray(spec['action_low']), np.asarray(spec['action_high'])
    if actions.shape != (n, len(low)) or np.any(actions < low - 1e-6) or np.any(actions > high + 1e-6):
        raise ValueError('Invalid action shape or bounds')
    if not all(np.isfinite(x).all() for x in (obs, actions, successors)):
        raise ValueError('Nonfinite demonstration values')
    for key in ('terminated', 'truncated'):
        if arrays[key].shape != (n, 1) or not np.isin(arrays[key], [0, 1]).all():
            raise ValueError(f'{key} must be binary [N,1]')
    ids = arrays['episode_id']
    if ids.shape != (n,) or ids.dtype.kind not in 'iu':
        raise ValueError('episode_id must be an integer vector')
    unique = np.unique(ids)
    ends = arrays['terminated'].astype(bool) | arrays['truncated'].astype(bool)
    for episode in unique:
        idx = np.flatnonzero(ids == episode)
        if np.any(np.diff(idx) != 1) or not ends[idx[-1], 0] or ends[idx[:-1]].any():
            raise ValueError('Each trajectory must be contiguous and complete')
        if len(idx) > 1 and not np.allclose(successors[idx[:-1]], obs[idx[1:]], atol=1e-5):
            raise ValueError('Broken trajectory continuity')
    if not 1 <= count <= len(unique):
        raise ValueError(f'Requested {count} trajectories; available {len(unique)}')
    chosen = np.random.default_rng(seed).permutation(unique)[:count]
    indices = np.concatenate([np.flatnonzero(ids == episode) for episode in chosen])
    # Same coordinates as CoPT: raw states, actions normalized to [-1, 1].
    unit_actions = 2 * (actions[indices] - low) / (high - low) - 1
    dataset = TensorDataset(torch.as_tensor(obs[indices], dtype=torch.float32),
                            torch.as_tensor(unit_actions, dtype=torch.float32))
    provenance = {'path': str(path.resolve()), 'sha256': file_digest(path),
                  'episode_ids': chosen.tolist(), 'transitions': len(indices),
                  'selection_seed': int(seed), 'quality': metadata.get('quality', 'unspecified')}
    return dataset, provenance
