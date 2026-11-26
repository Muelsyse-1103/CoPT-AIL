"""Self-contained, frozen mixtures of normalized BC action densities."""
from copy import deepcopy
import json
import math
from pathlib import Path

import torch
from torch import nn

from .data import file_sha256
from .networks import ObservationTransform, actor_from_config, normalize_action
from .rewards import FixedReward, read_pretrained
from .runtime import atomic_torch_save
from module.rot import TanhSquashedNormal, TruncatedNormal


def pack_members(paths, output):
    """Embed inference states, so an exported reward needs no member paths."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if not paths or len({str(Path(p).resolve()) for p in paths}) != len(paths):
        raise ValueError('Provide distinct member checkpoints.')
    members, reference, hashes, seeds = [], None, set(), set()
    for path in paths:
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if (payload.get('kind') != 'bc' or payload.get('format_version') != 1
                or payload.get('pretraining_method', {}).get('bc_objective') != 'fixed_std'
                or payload['model_config'].get('bc_fixed_std') is None):
            raise ValueError('Ensemble requires trained fixed-std BC checkpoints.')
        sampling = payload.get('sampling')
        protocol = (payload['env_spec'], payload['data'], payload['model_config'], payload['step'],
                    None if sampling is None else {k: sampling[k] for k in
                        ('scheme', 'block_size', 'validation_fraction', 'split_seed',
                         'training_indices', 'validation_indices', 'transform_fit')})
        if reference is not None and protocol != reference:
            raise ValueError('Members differ in environment, data, architecture, budget or validation split.')
        reference = protocol
        digest = file_sha256(path)
        seed = payload['training_signature']['seed']
        if digest in hashes or seed in seeds:
            raise ValueError('Duplicate member weights or pretraining seeds do not form an independent ensemble.')
        hashes.add(digest); seeds.add(seed)
        if members and any(not torch.equal(value, members[0]['transform'][key])
                           for key, value in payload['transform'].items()):
            raise ValueError('All members must share the same observation transform.')
        # Strictly reconstruct now, before admitting a checkpoint to the bundle.
        read_pretrained(path, payload['env_spec'], 'cpu')
        keep = ('actor', 'transform', 'model_config', 'pretraining_method', 'training_signature', 'step')
        member = {k: payload[k] for k in keep}
        member.update(source_sha256=digest, source_path=str(Path(path).resolve()), sampling=sampling)
        members.append(member)
    bundle = {'format_version': 1, 'kind': 'bc_ensemble', 'env_spec': reference[0],
              'data': reference[1], 'step': reference[3], 'members': members,
              'total_pretraining_updates': sum(m['step'] for m in members),
              'aggregation': 'log_arithmetic_mixture_of_normalized_densities',
              'policy_initialization': 'fresh; reward members are never PPO initializers'}
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(output, bundle)
    return bundle


class BCEnsembleReward(FixedReward):
    def __init__(self, actors, transform, spec, density_std=.3, member_metadata=None, **kwargs):
        if not actors or not math.isfinite(density_std) or density_std <= 0:
            raise ValueError('Nonempty ensemble and positive finite density_std required.')
        if kwargs.get('clip') is not None:
            raise ValueError('Normalized log-mixture reward must not be clipped.')
        super().__init__(spec, **kwargs, variant='ensemble_C1', member_count=len(actors),
                         aggregation='log_arithmetic_mixture_of_normalized_densities',
                         density_std=float(density_std), members=member_metadata or [],
                         reference='uniform_physical_action_bounds',
                         boundary='discounted_uniform_absorbing_zero_relative_reward',
                         time_limit='administrative_bootstrap', support=None)
        self.actors = nn.ModuleList([deepcopy(a) for a in actors])
        self.transform = deepcopy(transform)
        bounds = torch.tensor(spec['action_high']) - torch.tensor(spec['action_low'])
        self.register_buffer('log_uniform', -bounds.log().sum())
        self.register_buffer('action_scale', bounds / 2)
        self.register_buffer('density_std', torch.tensor(float(density_std), dtype=torch.float64))
        self.seal()  # eval() also freezes spectral-norm power iterations.

    def member_outputs(self, obs, action):
        """Differentiable input path for diagnostics; parameters remain frozen."""
        z, unit = self.transform(obs), normalize_action(action, self.spec)
        logps, means = [], []
        for actor in self.actors:
            # Evaluate one state at a time.  This keeps frozen reward replay
            # bitwise aligned with the environment's scalar transition call;
            # batched GEMM can otherwise differ by a few ulps on CPU.
            actor_logps, actor_means = [], []
            for state, act in zip(z.split(1), unit.split(1)):
                original = actor(state)
                calibrated_scale = torch.ones_like(original.scale) * self.density_std.to(unit.dtype)
                if isinstance(original, TruncatedNormal):
                    # Legacy BC: density_std is the width of a normalized,
                    # explicitly truncated Gaussian on the action interval.
                    dist = TruncatedNormal(original.loc, calibrated_scale,
                                           low=original.low, high=original.high, eps=original.eps)
                    log_prob = dist.log_prob(act).sum(-1, keepdim=True)
                elif isinstance(original, TanhSquashedNormal):
                    # Squashed BC: preserve the tanh action measure and its
                    # Jacobian while allowing the same frozen latent-width
                    # calibration used by the ensemble protocol.
                    dist = TanhSquashedNormal(original.loc, calibrated_scale, eps=original.eps)
                    log_prob = dist.log_prob(act, sum_last_dim=True).unsqueeze(-1)
                else:
                    raise TypeError('BC ensemble members must return TruncatedNormal or TanhSquashedNormal.')
                actor_logps.append(log_prob - self.action_scale.log().sum())
                actor_means.append(original.mean)
            logps.append(torch.cat(actor_logps, dim=0))
            means.append(torch.cat(actor_means, dim=0))
        return torch.stack(logps), torch.stack(means)

    def log_density(self, obs, action):
        logps, _ = self.member_outputs(obs, action)
        return torch.logsumexp(logps, dim=0) - math.log(len(self.actors))

    @torch.no_grad()
    def diagnostics(self, obs, action):
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.semantics.device)
        action = torch.as_tensor(action, dtype=torch.float32, device=self.semantics.device)
        logps, means = self.member_outputs(obs, action)
        mixture = torch.logsumexp(logps, dim=0) - math.log(len(self.actors))
        unit = normalize_action(action, self.spec)
        return {'calibrated_log_density': mixture, 'relative_reward_unscaled': mixture - self.log_uniform,
                'member_log_density_average': logps.mean(0),
                'ensemble_log_density_std': logps.std(0, unbiased=False),
                'ensemble_action_mean_variance': means.var(0, unbiased=False).mean(-1, keepdim=True),
                'mixture_jensen_gap': mixture - logps.mean(0),
                'support_weight': torch.ones_like(mixture), 'support_distance': torch.zeros_like(mixture),
                'action_mse': (unit - means.mean(0)).square().mean(-1, keepdim=True)}

    def raw_reward(self, obs, action, next_obs, terminated, env_reward):
        return self.log_density(obs, action) - self.log_uniform

    def export_metadata(self):
        return json.loads(bytes(self.semantics.cpu().tolist()).decode())


def load_ensemble(path, spec, device='cpu', density_std=.3, **kwargs):
    payload = torch.load(path, map_location=device, weights_only=True)
    if (payload.get('format_version') != 1 or payload.get('kind') != 'bc_ensemble'
            or payload['env_spec'] != spec or not payload.get('members')
            or payload.get('aggregation') != 'log_arithmetic_mixture_of_normalized_densities'):
        raise ValueError('Ensemble checkpoint format or environment mismatch.')
    actors, metadata = [], []
    for member in payload['members']:
        if member['model_config'].get('bc_fixed_std') is None:
            raise ValueError('Ensemble member is not fixed-std BC.')
        actor = actor_from_config('bc', spec, member['model_config']).to(device)
        actor.load_state_dict(member['actor'], strict=True)
        actor.eval()
        actors.append(actor)
        metadata.append({k: member[k] for k in ('source_sha256', 'training_signature', 'step', 'model_config')})
    transform = ObservationTransform(spec['obs_dim']).to(device)
    transform.load_state_dict(payload['members'][0]['transform'], strict=True)
    for member in payload['members'][1:]:
        if any(not torch.equal(v, member['transform'][k]) for k, v in transform.state_dict().items()):
            raise ValueError('Ensemble transform mismatch.')
    return payload, BCEnsembleReward(actors, transform, spec, density_std,
                                     member_metadata=metadata, **kwargs).to(device)
