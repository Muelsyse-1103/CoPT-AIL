import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from module.net import mlp
from module.discriminator import ShapedStdDiscriminator
from module.critic import DoubleQCritic
from module.rot import ActorStd, TanhSquashedNormal, sample_squashed_gaussian


class ObservationTransform(nn.Module):
    """Statistics fitted once to the selected demonstration observations."""
    def __init__(self, obs_dim, mean=None, std=None):
        super().__init__()
        self.register_buffer("mean", torch.zeros(obs_dim) if mean is None else torch.as_tensor(mean).float())
        self.register_buffer("std", torch.ones(obs_dim) if std is None else torch.as_tensor(std).float())

    @classmethod
    def fit(cls, observations, enabled=True):
        if not enabled:
            return cls(observations.shape[1])
        return cls(observations.shape[1], observations.mean(0), observations.std(0).clip(1e-3))

    def forward(self, obs):
        return (obs - self.mean) / self.std


class SquashedActor(nn.Module):
    """Continuous soft policy; log density includes the tanh Jacobian."""
    def __init__(self, obs_dim, action_dim, hidden_dim=256, hidden_depth=2,
                 log_std_bounds=(-5.0, 2.0)):
        super().__init__()
        self.trunk = mlp(obs_dim, hidden_dim, 2 * action_dim, hidden_depth)
        self.log_std_bounds = log_std_bounds

    def params(self, obs):
        mean, log_std = self.trunk(obs).chunk(2, dim=-1)
        return mean, log_std.clamp(*self.log_std_bounds)

    def forward(self, obs):
        """Return the same action distribution used by ``sample``/``log_prob``.

        Several frozen-reward diagnostics consume the legacy actor interface
        directly (``actor(obs).sample()`` and ``actor(obs).log_prob(a)``).
        Exposing the distribution here keeps those paths compatible while the
        explicit methods below retain support for a fixed noise bank.
        """
        mean, log_std = self.params(obs)
        return TanhSquashedNormal(mean, log_std.exp())

    def sample(self, obs, noise=None):
        mean, log_std = self.params(obs)
        return sample_squashed_gaussian(mean, log_std, noise)

    def log_prob(self, obs, action):
        action = action.clamp(-1 + 1e-6, 1 - 1e-6)
        mean, log_std = self.params(obs)
        z = torch.atanh(action)
        noise = (z - mean) / log_std.exp()
        base_lp = -0.5 * (noise.square() + 2 * log_std + math.log(2 * math.pi))
        jac = 2 * (math.log(2) - z - F.softplus(-2 * z))
        return (base_lp - jac).sum(-1, keepdim=True)

    def deterministic(self, obs):
        return self.params(obs)[0].tanh()

    def grad_pen(self, obs1, action1, obs2, action2, lambda_=1):
        """Gradient penalty for the frozen density score.

        This mirrors the native discriminator API for the opt-in BC GP
        ablation. The interpolation is in the normalized state-action space;
        no environment transition or stochastic policy sample is involved.
        """
        expert_data = torch.cat([obs1, action1], dim=1)
        policy_data = torch.cat([obs2, action2], dim=1)
        alpha = torch.rand(expert_data.size(0), 1, device=expert_data.device)
        alpha = alpha.expand_as(expert_data)
        interpolated = (alpha * expert_data + (1 - alpha) * policy_data).detach()
        interpolated.requires_grad_(True)
        state, action = torch.split(interpolated, [obs1.shape[1], action1.shape[1]], dim=1)
        score = self.log_prob(state, action)
        gradient = torch.autograd.grad(score, interpolated, torch.ones_like(score),
                                       create_graph=True, retain_graph=True,
                                       only_inputs=True)[0]
        return lambda_ * (gradient.norm(2, dim=1) - 1).pow(2).mean()


class SquashedBCActor(SquashedActor):
    """Squashed actor with the supervised BC interface.

    Its parameters are identical to ``SquashedActor`` so a BC checkpoint can
    initialize the IQ actor without changing the action measure.
    """
    def bc_loss(self, obs, action, pre_mse_coef=0.1):
        action = action.clamp(-1 + 1e-5, 1 - 1e-5)
        mean, _ = self.params(obs)
        nll = -self.log_prob(obs, action).mean()
        pre_mse = F.mse_loss(mean, torch.atanh(action))
        return nll + pre_mse_coef * pre_mse, {"nll": nll, "pre_mse": pre_mse}


class FixedStdBCActor(ShapedStdDiscriminator):
    """Same initialized architecture; variance head is unused in this ablation."""
    def __init__(self, repr_dim, action_dim, feature_dim, hidden_dim,
                 log_std_bounds=(-5, 2), *, fixed_std):
        super().__init__(repr_dim, action_dim, feature_dim, hidden_dim,
                         log_std_bounds=log_std_bounds)
        if not math.isfinite(fixed_std) or fixed_std <= 0:
            raise ValueError("fixed_std must be finite and positive.")
        self.fixed_std = float(fixed_std)


def actor_from_config(kind, env_spec, model):
    obs_dim, action_dim = env_spec["obs_dim"], len(env_spec["action_low"])
    backend = model.get('actor_backend', 'legacy')
    if backend not in ('legacy', 'native'):
        raise ValueError('model.actor_backend must be legacy or native')
    if backend == 'native':
        if model.get('bc_distribution') != 'squashed':
            raise ValueError('Native BC/IQ transfer requires bc_distribution=squashed')
        actor = ActorStd(obs_dim, action_dim, model['feature_dim'], model['bc_hidden_dim'],
                        log_std_bounds=tuple(model['log_std_bounds']),
                        action_distribution='squashed',
                        std_parameterization='clamp',
                        fixed_std=model.get('bc_fixed_std'),
                        initial_std=model.get('initial_std', .1))
        if model.get('bc_spectral_norm', False):
            from torch.nn.utils.parametrizations import spectral_norm
            for layer in list(actor.modules()):
                if isinstance(layer, nn.Linear):
                    spectral_norm(layer)
        return actor
    if kind == "bc":
        distribution = model.get("bc_distribution")
        if distribution not in (None, "legacy_truncated", "squashed"):
            raise ValueError("model.bc_distribution must be legacy_truncated or squashed")
        if distribution == "squashed":
            return SquashedBCActor(obs_dim, action_dim, model["hidden_dim"],
                                   model["hidden_depth"],
                                   tuple(model["log_std_bounds"]))
        if model.get("bc_fixed_std") is not None:
            actor = FixedStdBCActor(obs_dim, action_dim, model["feature_dim"], model["bc_hidden_dim"],
                                    tuple(model["log_std_bounds"]), fixed_std=model["bc_fixed_std"])
        else:
            actor = ShapedStdDiscriminator(
                obs_dim, action_dim, model["feature_dim"], model["bc_hidden_dim"],
                log_std_bounds=tuple(model["log_std_bounds"]))
        if model.get('bc_spectral_norm', False):
            from torch.nn.utils.parametrizations import spectral_norm
            for layer in list(actor.modules()):
                if isinstance(layer, nn.Linear):
                    spectral_norm(layer, n_power_iterations=1)
        return actor
    return SquashedActor(obs_dim, action_dim, model["hidden_dim"], model["hidden_depth"],
                         tuple(model["log_std_bounds"]))


def critic_from_config(env_spec, model):
    return DoubleQCritic(env_spec["obs_dim"], len(env_spec["action_low"]),
                         model["hidden_dim"], model["hidden_depth"], args=None)


def normalize_action(action, spec):
    low = torch.as_tensor(spec["action_low"], device=action.device, dtype=action.dtype)
    high = torch.as_tensor(spec["action_high"], device=action.device, dtype=action.dtype)
    return 2 * (action - low) / (high - low) - 1


def physical_action(action, spec):
    low, high = np.array(spec["action_low"]), np.array(spec["action_high"])
    return np.clip(low + (action + 1) * 0.5 * (high - low), low, high).astype(np.float32)
