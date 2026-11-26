"""Versioned density conventions and the Acme single-critic architecture."""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

from module.coherent import CoherentActor, DensityConfig, CoherentReward
from module.rot import sample_squashed_gaussian, tanh_log_abs_det_jacobian


@dataclass(frozen=True)
class ActorSettings(DensityConfig):
    density_mode: str = 'acme_tail'
    boundary_threshold: float = .999

    def __post_init__(self):
        super().__post_init__()
        if self.density_mode not in ('exact_tanh', 'acme_tail'):
            raise ValueError('Unknown reference density convention')
        if not math.isfinite(self.boundary_threshold) or not 0 < self.boundary_threshold < 1:
            raise ValueError('Invalid density boundary threshold')


def tail_log_prob(mean, log_std, action, threshold=.999):
    """Acme d92e23b TanhTransformedDistribution: average density in tail bins."""
    value = action.clamp(-threshold, threshold)
    latent, std = value.atanh(), log_std.exp()
    regular = -.5 * (((latent - mean) / std).square() + 2 * log_std + math.log(2 * math.pi))
    regular = regular - tanh_log_abs_det_jacobian(latent)
    inverse = math.atanh(threshold)
    left = torch.special.log_ndtr((-inverse - mean) / std) - math.log(1 - threshold)
    right = torch.special.log_ndtr((mean - inverse) / std) - math.log(1 - threshold)
    return torch.where(value <= -threshold, left, torch.where(value >= threshold, right, regular)).sum(-1, keepdim=True)


class ReferenceActor(CoherentActor):
    def forward(self, obs):
        mean, log_std = self.params(obs)
        return _DistributionView(mean, log_std, self.density)

    def density(self, mean, log_std, action):
        if self.settings.density_mode == 'acme_tail':
            return tail_log_prob(mean, log_std, action, self.settings.boundary_threshold)
        return CoherentActor.density(mean, log_std, action)

    def sample(self, obs, noise=None):
        mean, log_std = self.params(obs)
        action, log_prob, mode = sample_squashed_gaussian(mean, log_std, noise)
        if self.settings.density_mode == 'acme_tail':
            log_prob = self.density(mean, log_std, action)
        return action, log_prob, mode

    def distribution_settings(self):
        return dict(super().distribution_settings(), density_mode=self.settings.density_mode,
                    boundary_threshold=self.settings.boundary_threshold)

    def supervised_loss(self, obs, action, objective='faithful', pre_mse_coef=.1):
        if objective != 'faithful':
            raise ValueError('ReferenceActor study supports faithful supervised loss only')
        mean, log_std = self.params(obs, detach_variance_features=True)
        # Upstream MSE uses the original action, including exactly +/-1.
        mse = (mean.tanh() - action).square().mean()
        density_action = action if self.settings.density_mode == 'acme_tail' else action.clamp(-1 + 1e-5, 1 - 1e-5)
        nll = -self.density(mean.detach(), log_std, density_action).mean()
        pre_mse = (mean - action.clamp(-1 + 1e-5, 1 - 1e-5).atanh()).square().mean()
        return mse + nll, dict(mse=mse.detach(), nll=nll.detach(), pre_mse=pre_mse.detach(),
                              std=log_std.exp().mean().detach())


class _DistributionView:
    """Policy view with the same summed [batch, 1] log_prob as ReferenceActor."""
    def __init__(self, mean, log_std, density):
        self.loc, self.log_std, self._density = mean, log_std, density

    @property
    def mean(self):
        return self.loc.tanh()

    def mode(self):
        return self.loc.tanh()

    def log_prob(self, action):
        return self._density(self.loc, self.log_std, action)

    def rsample(self, sample_shape=torch.Size()):
        noise = torch.randn((*sample_shape, *self.loc.shape), device=self.loc.device, dtype=self.loc.dtype)
        return (self.loc + self.log_std.exp() * noise).tanh()

    @torch.no_grad()
    def sample(self, sample_shape=torch.Size()):
        return self.rsample(sample_shape)


def build_actor(settings, observation, state_dict=None, device='cpu'):
    settings = dict(settings)
    for name in ('hidden_sizes', 'log_std_bounds'):
        settings[name] = tuple(settings[name])
    actor = ReferenceActor(ActorSettings(**settings)).to(device)
    if observation.get('mode') != 'standardized':
        raise ValueError('Reference study retains standardized observations')
    actor.set_observation_stats(observation['mean'], observation['std'])
    if state_dict is not None:
        actor.load_state_dict(state_dict, strict=True)
        if actor.observation_settings() != observation:
            raise ValueError('Observation metadata and buffers differ')
    return actor


class AcmeSingleCritic(nn.Module):
    """Linear -> LN -> tanh -> Linear -> ELU -> Linear, with orthogonal weights."""
    def __init__(self, obs_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(obs_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim, eps=1e-5), nn.Tanh(), nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(), nn.Linear(hidden_dim, 1))
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, obs, action):
        return self.network(torch.cat((obs, action), -1))
