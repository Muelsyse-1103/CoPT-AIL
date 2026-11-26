"""Collect once, then freeze factual (state, recorded action, reward) trajectories."""
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from dataset.bc_dataset import file_digest, load_bc_dataset
from wrappers.fixed_bc_wrapper import make_bc_env, environment_spec
from reward_benchmark import FAMILY
from reward_benchmark.common import (check, digest, environment_config, load_policy, new_directory,
                                     read_json, verify_inputs, write_json)

FIELDS = ('obs', 'actions', 'next_obs', 'true_rewards', 'terminated', 'truncated')


def health(length, terminated, horizon):
    return 'early_failure' if terminated and length <= 30 else (
        'terminated' if terminated else ('full_horizon' if length == horizon else 'short_truncation'))


def validate_trajectory(arrays, spec):
    n = len(arrays['obs'])
    if not 0 < n <= spec['max_episode_steps']:
        raise ValueError('Empty/overlong trajectory')
    shapes = dict(obs=(n, spec['obs_dim']), next_obs=(n, spec['obs_dim']),
                  actions=(n, len(spec['action_low'])), true_rewards=(n,), terminated=(n,), truncated=(n,))
    for key, shape in shapes.items():
        if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
            raise ValueError(f'Invalid trajectory {key} shape or values')
    if np.abs(arrays['actions']).max() > 1. + 1e-6:
        raise ValueError('Expected unit actions in [-1, 1]')
    for key in ('terminated', 'truncated'):
        if not np.isin(arrays[key], [0, 1]).all():
            raise ValueError('Boundary flags must be binary')
    boundary = arrays['terminated'].astype(bool) | arrays['truncated'].astype(bool)
    if boundary[:-1].any() or not boundary[-1]:
        raise ValueError('Pool requires complete single episodes')
    if n > 1 and not np.allclose(arrays['next_obs'][:-1], arrays['obs'][1:], atol=1e-6, rtol=1e-6):
        raise ValueError('Trajectory continuity broken')


def normalize_actions(actions, spec):
    low, high = np.array(spec['action_low']), np.array(spec['action_high'])
    return ((2. * np.asarray(actions) - high - low) / (high - low)).astype(np.float32)


def import_npz(source, spec):
    with np.load(source['path'], allow_pickle=False) as z:
        ids = np.unique(z['episode_id'])
        # Reuse the existing strict spec/continuity/physical-action validation.
        load_bc_dataset(source['path'], spec, len(ids), 0, False)
        metadata = json.loads(str(z['metadata_json'].item()))
        for ep in ids:
            idx = np.flatnonzero(z['episode_id'] == ep)
            arrays = dict(obs=z['obs'][idx].astype(np.float32), actions=normalize_actions(z['actions'][idx], spec),
                          next_obs=z['next_obs'][idx].astype(np.float32), true_rewards=z['rewards'][idx].reshape(-1).astype(float),
                          terminated=z['terminated'][idx].reshape(-1).astype(bool), truncated=z['truncated'][idx].reshape(-1).astype(bool))
            yield int(ep), metadata['source_dataset'], arrays


def import_hdf5(source, spec, excluded):
    """Uniform episode sampling without return filtering; retained IDs are auditable."""
    metadata = read_json(Path(source['path']).with_name('metadata.json'))
    source_spec = json.loads(metadata['env_spec'])
    if (metadata['dataset_id'] != source['dataset'] or source_spec['id'] != spec['env_id']
            or source_spec['kwargs'] != spec['env_kwargs'] or source_spec['max_episode_steps'] != spec['max_episode_steps']):
        raise ValueError('Minari source dataset/environment metadata mismatch')
    action_spec = json.loads(metadata['action_space'])
    if action_spec['low'] != spec['action_low'] or action_spec['high'] != spec['action_high']:
        raise ValueError('Minari action bounds mismatch')
    with h5py.File(source['path'], 'r') as h:
        ids = sorted(int(k.removeprefix('episode_')) for k in h if k.startswith('episode_'))
        eligible = [i for i in ids if f"expert:{source['dataset']}:{i}" not in excluded]
        if source['episodes'] > len(eligible) or source['episodes'] < 1:
            raise ValueError('Insufficient disjoint expert episodes')
        selected = np.random.default_rng(source['seed']).permutation(eligible)[:source['episodes']]
        for ep in selected:
            g = h[f'episode_{ep}']
            obs = np.asarray(g['observations'], dtype=np.float32)
            yield int(ep), source['dataset'], dict(obs=obs[:-1], next_obs=obs[1:],
                actions=normalize_actions(g['actions'], spec), true_rewards=np.asarray(g['rewards'], float).reshape(-1),
                terminated=np.asarray(g['terminations'], bool).reshape(-1), truncated=np.asarray(g['truncations'], bool).reshape(-1))


@torch.no_grad()
def rollout(cfg, spec, actor, mode, reset_seed, noise_std=0.):
    env = make_bc_env(cfg)
    arrays = {k: [] for k in FIELDS}
    device = next(actor.parameters()).device if actor is not None else torch.device('cpu')
    generator = torch.Generator().manual_seed(reset_seed + 2027)
    rng = np.random.default_rng(reset_seed + 8027)
    try:
        if environment_spec(cfg, env) != spec:
            raise ValueError('Runtime environment spec differs from pool')
        obs, _ = env.reset(seed=reset_seed)
        position = float(env.unwrapped.data.qpos[0]) if hasattr(env.unwrapped, 'data') else None
        for _ in range(spec['max_episode_steps']):
            if mode == 'random':
                action = rng.uniform(-1., 1., len(spec['action_low'])).astype(np.float32)
            else:
                x = torch.as_tensor(obs, dtype=torch.float32, device=device)[None]
                if mode == 'stochastic':
                    noise = torch.randn((1, actor.settings.action_dim), generator=generator).to(device)
                    action = actor.sample(x, noise)[0][0].cpu().numpy()
                elif mode in ('deterministic', 'noisy'):
                    action = actor.deterministic(x)[0].cpu().numpy()
                    if mode == 'noisy':
                        action = np.clip(action + rng.normal(0, noise_std, action.shape), -1, 1).astype(np.float32)
                else:
                    raise ValueError(f'Unsupported rollout mode: {mode}')
            following, true, term, trunc, _ = env.step(action)
            for key, value in zip(FIELDS, (obs, action, following, true, term, trunc)):
                arrays[key].append(np.array(value, copy=True))
            obs = following
            if term or trunc:
                break
        displacement = float(env.unwrapped.data.qpos[0]) - position if position is not None else None
    finally:
        env.close()
    arrays = {k: np.asarray(v, dtype=bool if k in ('terminated', 'truncated') else float if k == 'true_rewards' else np.float32)
              for k, v in arrays.items()}
    validate_trajectory(arrays, spec)
    return arrays, displacement


def build_pool(config, output, device='cpu'):
    receipt = check(config)
    output = new_directory(output)
    spec = receipt['spec']
    excluded = {f"expert:{receipt['source_dataset']}:{ep}" for ep in receipt['train_ids']}
    # Reserve every explicitly provided episode before sampling any HDF5 source.
    reserved = set(excluded)
    for source in config['pool']['sources']:
        if source['type'] == 'npz':
            for ep, dataset, _ in import_npz(source, spec):
                key = f'expert:{dataset}:{ep}'
                if key in reserved:
                    raise ValueError('Expert overlap with training/another pool source')
                reserved.add(key)
    columns, rows, offsets, seen = {k: [] for k in FIELDS}, [], [0], set(excluded)

    def append(source, split, mode, key, arrays, displacement=None, **extra):
        if split not in ('dev', 'test'):
            raise ValueError('Unknown pool split')
        validate_trajectory(arrays, spec)
        n = len(arrays['obs'])
        uid = f"{source['id']}:{split}:{mode}:{key}"
        if any(r['uid'] == uid for r in rows):
            raise ValueError('Duplicate trajectory UID')
        row = dict(uid=uid, cluster=key, source=source['id'], family=source['family'], mode=mode, split=split,
                   length=n, terminated=bool(arrays['terminated'][-1]), truncated=bool(arrays['truncated'][-1]),
                   health=health(n, bool(arrays['terminated'][-1]), spec['max_episode_steps']),
                   displacement=displacement, **extra)
        rows.append(row)
        for k in FIELDS:
            columns[k].append(arrays[k])
        offsets.append(offsets[-1] + n)

    cfg = environment_config(config)
    for source in config['pool']['sources']:
        if source['type'] in ('npz', 'hdf5'):
            episodes = (import_npz(source, spec) if source['type'] == 'npz'
                        else import_hdf5(source, spec, reserved))
            for ep, dataset, arrays in episodes:
                key = f'expert:{dataset}:{ep}'
                if key in seen:
                    raise ValueError('Expert overlap with training/another pool source')
                seen.add(key)
                reserved.add(key)
                append(source, source['split'], 'recorded', key, arrays, episode_id=ep, dataset=dataset)
        elif source['type'] in ('policy', 'random'):
            actor = load_policy(source['path'], spec, device) if source['type'] == 'policy' else None
            for split, seeds in config['pool']['reset_seeds'].items():
                for mode in source.get('modes', ['random']):
                    if (actor is None) != (mode == 'random'):
                        raise ValueError('Policy/random source and mode disagree')
                    if mode == 'noisy' and source.get('noise_std', 0) <= 0:
                        raise ValueError('Noisy behavior requires a positive action noise std')
                    for seed in seeds:
                        arrays, displacement = rollout(cfg, spec, actor, mode, seed, source.get('noise_std', 0))
                        append(source, split, mode, f'reset:{seed}', arrays, displacement, reset_seed=seed)
        else:
            raise ValueError('Unsupported trajectory source type')
    data_path = output / 'trajectories.npz'
    np.savez_compressed(data_path, offsets=np.array(offsets, dtype=np.int64), **{k: np.concatenate(v) for k, v in columns.items()})
    manifest = dict(format=FAMILY, kind='factual_trajectory_pool', spec=spec, rows=rows,
                    data_sha256=file_digest(data_path), recipe=config['pool'], provenance=receipt,
                    action_semantics='recorded unit actions; no candidate-dependent action replacement',
                    split_note='Explicit dev/test separation; a split name does not prove historical blindness')
    manifest['signature'] = digest(manifest)
    verify_inputs(receipt['inputs'])
    write_json(output / 'manifest.json', manifest)
    # Verify the serialized product, not just the in-memory objects.
    load_pool(output)
    return dict(directory=str(output), trajectories=len(rows), transitions=offsets[-1], signature=manifest['signature'])


def load_pool(directory):
    directory = Path(directory)
    manifest = read_json(directory / 'manifest.json')
    signature = manifest.pop('signature')
    if manifest.get('format') != FAMILY or digest(manifest) != signature:
        raise ValueError('Pool manifest changed or has unknown format')
    manifest['signature'] = signature
    if file_digest(directory / 'trajectories.npz') != manifest['data_sha256']:
        raise ValueError('Frozen trajectory pool hash mismatch')
    with np.load(directory / 'trajectories.npz', allow_pickle=False) as z:
        arrays = {k: z[k] for k in (*FIELDS, 'offsets')}
    offsets = arrays['offsets']
    if (offsets.dtype.kind not in 'iu' or len(offsets) != len(manifest['rows']) + 1 or offsets[0] != 0
            or np.any(np.diff(offsets) <= 0) or any(len(arrays[k]) != offsets[-1] for k in FIELDS)):
        raise ValueError('Corrupt ragged trajectory offsets')
    clusters = {'dev': set(), 'test': set()}
    uids = set()
    for row, start, end in zip(manifest['rows'], offsets[:-1], offsets[1:]):
        if row['uid'] in uids or row['length'] != end - start or row['split'] not in clusters:
            raise ValueError('Corrupt trajectory metadata')
        uids.add(row['uid'])
        clusters[row['split']].add(row['cluster'])
        validate_trajectory({k: arrays[k][start:end] for k in FIELDS}, manifest['spec'])
    if clusters['dev'] & clusters['test']:
        raise ValueError('Development/test trajectory clusters overlap')
    return manifest, arrays
