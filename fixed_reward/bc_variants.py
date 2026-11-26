"""Reproducible temporal splits and block bootstrap for frozen BC rewards."""
import hashlib

import numpy as np
import torch


def blocked_sampling(data, settings):
    """Split whole temporal blocks first, then bootstrap training blocks only.

    The same split (and observation transform) is shared by every ensemble
    member. Validation blocks never enter the bootstrap or normalization fit.
    These are correlated within-trajectory validation data, not new episodes.
    """
    settings = dict(settings)
    if set(settings) != {'block_size', 'validation_fraction', 'split_seed', 'bootstrap_seed'}:
        raise ValueError('Sampling requires block_size, validation_fraction, split_seed, bootstrap_seed.')
    size = settings['block_size']
    fraction = settings['validation_fraction']
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError('block_size must be a positive integer.')
    if not np.isfinite(fraction) or not 0 < fraction < .5:
        raise ValueError('validation_fraction must be between 0 and .5.')
    for name in ('split_seed', 'bootstrap_seed'):
        if not isinstance(settings[name], int) or settings[name] < 0:
            raise ValueError(f'{name} must be a nonnegative integer.')
    blocks = []
    for episode in np.unique(data.arrays['episode_id']):
        indices = np.flatnonzero(data.arrays['episode_id'] == episode)
        blocks.extend(indices[start:start + size] for start in range(0, len(indices), size))
    if len(blocks) < 4:
        raise ValueError('Too few temporal blocks: need at least four.')
    order = np.random.default_rng(settings['split_seed']).permutation(len(blocks))
    count = max(1, int(len(blocks) * fraction))
    validation_blocks = np.sort(order[:count])
    training_blocks = np.sort(order[count:])
    draws = np.random.default_rng(settings['bootstrap_seed']).choice(
        training_blocks, len(training_blocks), replace=True)
    training = np.sort(np.concatenate([blocks[i] for i in training_blocks]))
    validation = np.sort(np.concatenate([blocks[i] for i in validation_blocks]))
    multiplicity = np.bincount(np.concatenate([blocks[i] for i in draws]), minlength=len(data))
    probabilities = multiplicity / multiplicity.sum()
    metadata = {'scheme': 'temporal_holdout_then_block_bootstrap_v1', **settings,
                'training_indices': training.tolist(), 'validation_indices': validation.tolist(),
                'bootstrap_block_ids': draws.tolist(), 'multiplicities': multiplicity.tolist(),
                'probabilities_sha256': hashlib.sha256(probabilities.astype('<f8').tobytes()).hexdigest(),
                'transform_fit': 'training_partition_before_bootstrap',
                'validation_scope': 'correlated_within_one_selected_trajectory'}
    return probabilities, training, validation, metadata


@torch.no_grad()
def validation_metrics(actor, transform, data, indices, spec, batch_size=256):
    from .networks import normalize_action
    device = next(actor.parameters()).device
    nll, error, count = 0., 0., 0
    was_training = actor.training
    actor.eval()  # SN power-iteration buffers must not learn from validation.
    try:
        for start in range(0, len(indices), batch_size):
            ids = indices[start:start + batch_size]
            obs = torch.as_tensor(data.arrays['obs'][ids], device=device)
            actions = normalize_action(torch.as_tensor(data.arrays['actions'][ids], device=device), spec)
            distribution = actor(transform(obs))
            nll -= distribution.log_prob(actions).sum(-1).sum().item()
            error += (distribution.mean - actions).square().mean(-1).sum().item()
            count += len(ids)
    finally:
        actor.train(was_training)
    return {'transitions': count, 'nll': nll / count, 'action_mse': error / count}
