"""CSIL density components using CoPT's action and observation conventions.

Paper/code reference: google-deepmind/csil @ f23a89b67e5a81e5de54da04155870bdb6e87560.
The native branch wraps ActorStd without changing the historical BC pipeline.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import math

import torch
from torch import nn
from torch.nn import functional as F

from module.rot import ActorStd, TanhSquashedNormal, sample_squashed_gaussian, tanh_log_abs_det_jacobian


CSIL_TRIANGLE_VERSION = 'csil_f23a89b'
LEGACY_TRIANGLE_VERSION = 'legacy_sqrt2_v1'
UPSTREAM_TRIANGLE_GAIN = 1.1107207345


def triangle_activation(value, version=CSIL_TRIANGLE_VERSION):
    """Pinned upstream triangle, with an explicit old-checkpoint compatibility path.

    At cusps the corrected branch follows upstream's floor/right-branch choice.
    The legacy operation order is intentionally unchanged to preserve frozen
    rewards, including their floating-point values, when loading old models.
    """
    if version == LEGACY_TRIANGLE_VERSION:
        phase = torch.remainder(value + math.pi / 2, 2 * math.pi)
        return math.sqrt(2.) * (math.pi / 2 - (phase - math.pi).abs())
    if version != CSIL_TRIANGLE_VERSION:
        raise ValueError('Unknown triangle activation version')
    periods = torch.floor(value / math.pi + .5)
    sign = torch.where(periods.remainder(2) == 0, 1., -1.)
    return UPSTREAM_TRIANGLE_GAIN * ((value - math.pi * periods) * sign)


@dataclass(frozen=True)
class DensityConfig:
    obs_dim: int
    action_dim: int
    architecture: str = 'hetstat'
    feature_dim: int = 50
    hidden_dim: int = 1024
    hidden_sizes: tuple = (256, 256)
    bottleneck: int = 12
    stationary_features: int = 256
    activation: str = 'triangle'
    triangle_version: str = CSIL_TRIANGLE_VERSION
    prior_variance: float = .75
    min_variance: float = 1e-5
    fixed_std: float | None = None
    initial_std: float = .1
    log_std_bounds: tuple = (-5., 2.)

    def __post_init__(self):
        if self.architecture not in ('native', 'hetstat'):
            raise ValueError('architecture must be native or hetstat')
        if self.activation not in ('triangle', 'sin', 'linear'):
            raise ValueError('Unknown stationary activation')
        if self.triangle_version not in (CSIL_TRIANGLE_VERSION, LEGACY_TRIANGLE_VERSION):
            raise ValueError('Unknown triangle activation version')
        if min(self.obs_dim, self.action_dim, self.feature_dim, self.hidden_dim,
               self.bottleneck, self.stationary_features, *self.hidden_sizes) < 1:
            raise ValueError('Density dimensions must be positive')
        if self.stationary_features % 2:
            raise ValueError('stationary_features must be even')
        if not 0 < self.min_variance < self.prior_variance or not math.isfinite(self.prior_variance):
            raise ValueError('Require finite 0 < min_variance < prior_variance')
        if self.fixed_std is not None and (not math.isfinite(self.fixed_std) or self.fixed_std <= 0):
            raise ValueError('fixed_std must be positive')
        if not math.isfinite(self.initial_std) or self.initial_std <= 0:
            raise ValueError('initial_std must be positive')
        if len(self.log_std_bounds) != 2 or not all(map(math.isfinite, self.log_std_bounds)) or self.log_std_bounds[0] >= self.log_std_bounds[1]:
            raise ValueError('Invalid log_std_bounds')


class CoherentActor(nn.Module):
    def __init__(self, settings: DensityConfig):
        super().__init__()
        self.settings = settings
        d = settings.action_dim
        self.register_buffer('observation_mean', torch.zeros(settings.obs_dim))
        self.register_buffer('observation_std', torch.ones(settings.obs_dim))
        self.standardized = False
        if settings.architecture == 'native':
            self.model = ActorStd(settings.obs_dim, d, settings.feature_dim, settings.hidden_dim,
                log_std_bounds=settings.log_std_bounds, action_distribution='squashed',
                std_parameterization='clamp', fixed_std=settings.fixed_std)
            # Preserve the native fixed-std initialization, including its unused rows.
            if settings.fixed_std is None:
                self._initialize_native_variance(settings.initial_std)
        else:
            dims = (settings.obs_dim, *settings.hidden_sizes, settings.bottleneck)
            layers = []
            for n, m in zip(dims[:-1], dims[1:]):
                layer = nn.Linear(n, m)
                nn.init.orthogonal_(layer.weight)
                nn.init.zeros_(layer.bias)
                layers.extend((layer, nn.ELU()))
            self.encoder = nn.Sequential(*layers)
            f = settings.stationary_features
            self.frequencies = nn.Parameter(torch.randn(settings.bottleneck, f // 2))
            self.log_lengthscales = nn.Parameter(torch.full((settings.bottleneck,), -5.))
            self.mean_weights = nn.Parameter(torch.zeros(f, d))
            rows, cols = torch.tril_indices(f, f)
            self.register_buffer('tril_rows', rows)
            self.register_buffer('tril_cols', cols)
            self.cholesky_raw = nn.Parameter(torch.zeros(d, len(rows)))

    def _initialize_native_variance(self, std):
        with torch.no_grad():
            self.model.policy[-1].weight[self.settings.action_dim:].zero_()
            self.model.policy[-1].bias[self.settings.action_dim:].fill_(math.log(std))

    def set_observation_stats(self, mean, std):
        mean, std = [torch.as_tensor(x, dtype=torch.float32, device=self.observation_mean.device) for x in (mean, std)]
        if mean.shape != self.observation_mean.shape or std.shape != mean.shape or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std > 0).all():
            raise ValueError('Invalid observation statistics')
        self.observation_mean.copy_(mean)
        self.observation_std.copy_(std)
        self.standardized = True

    def observation_settings(self):
        if not self.standardized:
            return dict(mode='raw')
        return dict(mode='standardized', mean=self.observation_mean.cpu().tolist(), std=self.observation_std.cpu().tolist())

    def transform_observation(self, obs):
        return (obs - self.observation_mean) / self.observation_std if self.standardized else obs

    def architecture_settings(self):
        return asdict(self.settings)

    @property
    def log_std_bounds(self):
        if self.settings.architecture == 'hetstat':
            return (.5 * math.log(self.settings.prior_variance) + math.log(math.tanh(math.sqrt(self.settings.min_variance))),
                    .5 * math.log(self.settings.prior_variance))
        return tuple(self.settings.log_std_bounds)

    def distribution_settings(self):
        result = dict(action_distribution='squashed', std_parameterization='clamp' if self.settings.architecture == 'native' else 'predictive_covariance',
                    fixed_std=self.settings.fixed_std, log_std_bounds=list(self.log_std_bounds))
        # Preserve historical v1 distribution metadata exactly. Corrected
        # triangle models explicitly expose their transform to frozen guards.
        if (self.settings.architecture == 'hetstat' and self.settings.activation == 'triangle'
                and self.settings.triangle_version != LEGACY_TRIANGLE_VERSION):
            result['triangle_version'] = self.settings.triangle_version
        return result

    def features(self, obs):
        x = self.encoder(self.transform_observation(obs))
        wx = (x * self.log_lengthscales.clamp(-12, 12).exp()) @ self.frequencies
        def periodic(v):
            if self.settings.activation == 'sin':
                return v.sin() + v.cos()
            if self.settings.activation == 'linear':
                return v
            return triangle_activation(v, self.settings.triangle_version)
        return torch.cat((periodic(wx + math.pi / 4), periodic(wx - math.pi / 4)), -1) / math.sqrt(self.settings.stationary_features)

    def params(self, obs, detach_variance_features=False):
        if self.settings.architecture == 'native':
            x = self.model.trunk(self.transform_observation(obs))
            x = self.model.policy[:-1](x)
            head, d = self.model.policy[-1], self.settings.action_dim
            mean, log_std = head(x).chunk(2, dim=-1)
            if detach_variance_features:
                log_std = F.linear(x.detach(), head.weight[d:], head.bias[d:])
            log_std = log_std.clamp(*self.log_std_bounds)
        else:
            features = self.features(obs)
            mean = features @ self.mean_weights
            features = features.detach() if detach_variance_features else features
            d, f = self.settings.action_dim, self.settings.stationary_features
            # Packed lower triangle; exponentiated diagonal gives a PSD covariance.
            diagonal = self.tril_rows == self.tril_cols
            entries = torch.where(diagonal[None], self.cholesky_raw.clamp(-12, 12).exp(), self.cholesky_raw)
            chol = features.new_zeros(d, f, f)
            chol[:, self.tril_rows, self.tril_cols] = entries
            projection = torch.einsum('bi,dij->bdj', features, chol)
            variance = projection.square().sum(-1)
            std = math.sqrt(self.settings.prior_variance) * torch.tanh((variance + self.settings.min_variance).sqrt())
            log_std = std.log()
        if self.settings.fixed_std is not None:
            log_std = torch.full_like(mean, math.log(self.settings.fixed_std))
        return mean, log_std

    def forward(self, obs):
        mean, log_std = self.params(obs)
        return TanhSquashedNormal(mean, log_std.exp())

    def deterministic(self, obs):
        return self.params(obs)[0].tanh()

    def sample(self, obs, noise=None):
        mean, log_std = self.params(obs)
        return sample_squashed_gaussian(mean, log_std, noise)

    @staticmethod
    def density(mean, log_std, action):
        latent = torch.atanh(action.clamp(-1 + 1e-6, 1 - 1e-6))
        base = -.5 * (((latent - mean) / log_std.exp()).square() + 2 * log_std + math.log(2 * math.pi))
        return (base - tanh_log_abs_det_jacobian(latent)).sum(-1, keepdim=True)

    def log_prob(self, obs, action):
        return self.density(*self.params(obs), action)

    def supervised_loss(self, obs, action, objective='faithful', pre_mse_coef=.1):
        action = action.clamp(-1 + 1e-5, 1 - 1e-5)
        mean, log_std = self.params(obs, detach_variance_features=objective in ('faithful', 'calibrate'))
        mse = (mean.tanh() - action).square().mean()
        nll = -self.density(mean, log_std, action).mean()
        pre_mse = (mean - torch.atanh(action)).square().mean()
        if objective == 'current':
            loss = nll + pre_mse_coef * pre_mse
        elif objective == 'action_mse':
            loss = mse
        elif objective in ('faithful', 'calibrate'):
            variance_nll = -self.density(mean.detach(), log_std, action).mean()
            loss = variance_nll + (mse if objective == 'faithful' else 0.)
        else:
            raise ValueError('Unknown BC objective')
        return loss, dict(mse=mse.detach(), nll=nll.detach(), pre_mse=pre_mse.detach(), std=log_std.exp().mean().detach())

    def learn_variance(self, calibrate_only=False):
        """Preserve the entire initial distribution when unfreezing fixed std."""
        if self.settings.fixed_std is not None:
            if self.settings.architecture != 'native':
                raise ValueError('Fixed-std HetStat conversion is not supported')
            std = self.settings.fixed_std
            self.settings = replace(self.settings, fixed_std=None)
            self.model.fixed_std = None
            self._initialize_native_variance(std)
        self.requires_grad_(True)
        if calibrate_only:
            if self.settings.architecture == 'native':
                self.model.trunk.requires_grad_(False)
                self.model.policy[:-1].requires_grad_(False)
                # Mean rows have exactly zero gradient; Adam uses no weight decay.
            else:
                for name, parameter in self.named_parameters():
                    parameter.requires_grad_(name == 'cholesky_raw')
        return self


def gaussian_kl(actor, reference, obs):
    """Exact KL for policies sharing the same tanh bijection, summed over actions."""
    mean, log_std = actor.params(obs)
    with torch.no_grad():
        ref_mean, ref_log_std = reference.params(obs)
    return (ref_log_std - log_std + .5 * ((2 * (log_std - ref_log_std)).exp()
            + ((mean - ref_mean) / ref_log_std.exp()).square() - 1.)).sum(-1, keepdim=True)


class CoherentReward(nn.Module):
    """Raw log-density ratio / d. The existing RewardTransform applies outer scale."""
    def __init__(self, actor, prior='uniform', per_action_dim=True, frozen=True):
        super().__init__()
        if prior not in ('uniform', 'none'):
            raise ValueError('reward prior must be uniform or none')
        self.actor = deepcopy(actor)
        self.prior = prior
        self.scale = 1 / actor.settings.action_dim if per_action_dim else 1.
        self.actor.requires_grad_(not frozen)
        self.eval()
        self.log_std_bounds = actor.log_std_bounds
        self._fixed_bc_log_std_bounds = tuple(self.log_std_bounds)
        self._fixed_bc_distribution = self.distribution_settings()

    def distribution_settings(self):
        return dict(self.actor.distribution_settings(), reward_prior=self.prior)

    def observation_settings(self):
        return self.actor.observation_settings()

    def forward(self, obs, action):
        value = self.actor.log_prob(obs, action)
        if self.prior == 'uniform':
            value = value + self.actor.settings.action_dim * math.log(2.)
        return self.scale * value


def actor_from_settings(settings, observation, state_dict=None, device='cpu'):
    settings = dict(settings)
    if state_dict is not None and 'triangle_version' not in settings:
        # v1 checkpoints predate versioning and used sqrt(2), including the
        # original fold arithmetic. Never reinterpret them as corrected models.
        settings['triangle_version'] = LEGACY_TRIANGLE_VERSION
    for key in ('hidden_sizes', 'log_std_bounds'):
        if key in settings:
            settings[key] = tuple(settings[key])
    actor = CoherentActor(DensityConfig(**settings)).to(device)
    if observation.get('mode') == 'standardized':
        actor.set_observation_stats(observation['mean'], observation['std'])
    elif observation != {'mode': 'raw'}:
        raise ValueError('Invalid observation metadata')
    if state_dict is not None:
        actor.load_state_dict(state_dict, strict=True)
        if actor.observation_settings() != observation:
            raise ValueError('Observation buffers differ from checkpoint metadata')
    return actor
