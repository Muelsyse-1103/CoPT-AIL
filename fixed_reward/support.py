"""Frozen state support fitted only to the checkpoint's selected demonstrations."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn


class FrozenStateSupport(nn.Module):
    def __init__(self, reference, d0, d1, metadata):
        super().__init__()
        if not np.isfinite([d0, d1]).all() or not 0 < d0 < d1:
            raise ValueError('Support thresholds require finite 0 < d0 < d1.')
        self.register_buffer('reference', torch.as_tensor(reference, dtype=torch.float32).clone())
        self.register_buffer('thresholds', torch.tensor([d0, d1], dtype=torch.float64))
        self.metadata = deepcopy(metadata)
        self.requires_grad_(False)

    @classmethod
    def fit(cls, data, transform, exclusion=20, quantile=.9, multiplier=2.):
        if exclusion < 0 or not 0 < quantile < 1 or multiplier <= 1:
            raise ValueError('Invalid frozen support calibration parameters.')
        # Fit on CPU for identical thresholds across preflight/training devices.
        obs = torch.as_tensor(data.arrays['obs'], dtype=torch.float32)
        reference = (obs - transform.mean.detach().cpu()) / transform.std.detach().cpu()
        ids = torch.as_tensor(data.arrays['episode_id'])
        index = torch.arange(len(obs))
        distances = []
        for start in range(0, len(obs), 128):
            sl = slice(start, start+128)
            distance = torch.cdist(reference[sl], reference, compute_mode='donot_use_mm_for_euclid_dist')
            excluded = ((ids[sl, None] == ids[None, :])
                        & ((index[sl, None]-index[None, :]).abs() <= exclusion))
            distance.masked_fill_(excluded, float('inf'))
            distances.append(distance.min(1).values)
        heldout = torch.cat(distances).numpy()
        if not np.isfinite(heldout).all():
            raise ValueError('Too few demonstration states outside the temporal exclusion window.')
        d0 = float(np.quantile(heldout, quantile))
        metadata = {'method': 'nearest_standardized_state_temporal_exclusion_v1',
                    'data': deepcopy(data.provenance), 'exclusion': int(exclusion),
                    'quantile': float(quantile), 'multiplier': float(multiplier),
                    'reference_points': len(obs), 'd0': d0, 'd1': d0*multiplier,
                    'leave_block_distance_mean': float(heldout.mean()),
                    'leave_block_distance_p95': float(np.quantile(heldout, .95)),
                    'prefix30_leave_block_distance_mean': float(heldout[:30].mean())}
        return cls(reference, d0, d0*multiplier, metadata)

    def forward(self, standardized_obs):
        distances = []
        for chunk in standardized_obs.split(128):
            distances.append(torch.cdist(chunk, self.reference,
                                         compute_mode='donot_use_mm_for_euclid_dist').min(1).values)
        distance = torch.cat(distances)[:, None]
        d0, d1 = self.thresholds.to(distance.dtype).unbind()
        weight = ((d1-distance)/(d1-d0)).clamp(0, 1)
        return weight, distance
