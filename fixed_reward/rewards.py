"""Frozen reward models. No running statistics or online reward optimizer."""
from copy import deepcopy
import hashlib
import json
import math

import torch
from torch import nn

from .networks import (ObservationTransform, actor_from_config, critic_from_config,
                       normalize_action)
from module.discriminator import ShapedStdDiscriminator
from module.rot import ActorStd, TruncatedNormal


def module_digest(module):
    digest = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(key.encode())
        digest.update(str((array.dtype, array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


class FixedReward(nn.Module):
    def __init__(self, spec, scale=1.0, clip=None, **semantics):
        super().__init__()
        if scale <= 0 or (clip is not None and clip <= 0):
            raise ValueError("Reward scale and optional symmetric clip must be positive.")
        self.spec, self.scale, self.clip = deepcopy(spec), float(scale), clip
        description = {"class": type(self).__name__, "spec": spec, "scale": scale,
                       "clip": clip, **semantics}
        self.register_buffer("semantics", torch.tensor(list(json.dumps(description, sort_keys=True).encode()),
                                                       dtype=torch.uint8))

    def seal(self):
        self.requires_grad_(False)
        self.train(False)
        self.initial_digest = module_digest(self)
        self.initial_runtime = self.runtime_settings()
        return self

    def runtime_settings(self):
        settings = {name: getattr(self, name) for name in
                           ("spec", "scale", "clip", "gamma", "temperature", "mc_samples", "mc_mode")
                           if hasattr(self, name)}
        actor = getattr(self, 'actor', None)
        if hasattr(actor, 'distribution_settings'):
            settings['actor_distribution'] = actor.distribution_settings()
        elif hasattr(actor, 'log_std_bounds'):
            settings['actor_log_std_bounds'] = list(actor.log_std_bounds)
        return json.dumps(settings, sort_keys=True)

    def train(self, mode=True):
        return super().train(False)

    def assert_frozen(self):
        if (any(p.requires_grad for p in self.parameters()) or module_digest(self) != self.initial_digest
                or self.runtime_settings() != self.initial_runtime):
            raise RuntimeError("Frozen reward parameters, statistics, or metadata changed.")

    @torch.no_grad()
    def reward(self, obs, action, next_obs, terminated, env_reward=None):
        device = self.semantics.device
        tensors = [torch.as_tensor(x, device=device, dtype=torch.float32)
                   for x in (obs, action, next_obs, terminated)]
        obs, action, next_obs, terminated = tensors
        if obs.ndim != 2 or action.ndim != 2 or next_obs.shape != obs.shape:
            raise ValueError("Reward inputs must be batched transitions.")
        if terminated.shape != (len(obs), 1):
            raise ValueError("terminated must have shape [batch, 1], excluding time-limit truncation.")
        value = self.raw_reward(obs, action, next_obs, terminated, env_reward) * self.scale
        if self.clip is not None:
            value = value.clamp(-self.clip, self.clip)
        if value.shape != (len(obs), 1) or not torch.isfinite(value).all():
            raise FloatingPointError("Reward returned nonfinite values or an invalid shape.")
        return value


class BCReward(FixedReward):
    def __init__(self, actor, transform, spec, **kwargs):
        super().__init__(spec, **kwargs)
        # Keep the actor.* checkpoint keys and policy interface. The same
        # module is the native discriminator; no second set of weights exists.
        self.actor = (ShapedStdDiscriminator.from_actor(actor)
                      if isinstance(actor, ActorStd) else deepcopy(actor))
        self.transform = deepcopy(transform)
        self.seal()

    @property
    def discriminator(self):
        return self.actor if isinstance(self.actor, ShapedStdDiscriminator) else None

    def runtime_settings(self):
        settings = json.loads(super().runtime_settings())
        if self.discriminator is not None:
            settings["discriminator"] = {
                "scale": self.discriminator.scale,
                "log_std_bounds": list(self.discriminator.log_std_bounds),
                "fixed_std": getattr(self.discriminator, "fixed_std", None)}
            settings['discriminator'].update(self.discriminator.distribution_settings())
        return json.dumps(settings, sort_keys=True)

    def raw_reward(self, obs, action, next_obs, terminated, env_reward):
        unit_action = normalize_action(action, self.spec)
        # Density in physical action coordinates, including affine Jacobian.
        scale = (torch.tensor(self.spec["action_high"], device=obs.device)
                 - torch.tensor(self.spec["action_low"], device=obs.device)) / 2
        state = self.transform(obs)
        # Generic analytic actors remain supported by the public test/probe API.
        score = (self.discriminator(state, unit_action) if self.discriminator is not None
                 else self.actor.log_prob(state, unit_action))
        return score - scale.log().sum()


class BCRelativeReward(FixedReward):
    """Log density ratio with zero-reward uniform absorbing failure state.

    C1 uses the original density; C3 mixes it with a uniform density using a
    frozen state-only gate. TimeLimit remains administrative, with bootstrap.
    """
    def __init__(self, actor, transform, spec, variant, support=None, density_std=None, **kwargs):
        if variant not in ('C1', 'C3') or (support is not None) != (variant == 'C3'):
            raise ValueError('C1 has no support gate; C3 requires frozen support.')
        if kwargs.get('clip') is not None:
            raise ValueError('C1/C3 require unclipped log-density-ratio reward.')
        calibration = {}
        if density_std is not None:
            if variant != 'C1' or not math.isfinite(density_std) or density_std <= 0:
                raise ValueError('A positive finite density_std is supported only for C1 without a gate.')
            calibration = {'density_calibration': {
                'method': 'frozen_truncated_normal_width_v1',
                'std': float(density_std), 'coordinate_system': 'normalized_minus1_plus1',
                'source_fixed_std': getattr(actor, 'fixed_std', None),
                'mean': 'unchanged_pretrained_bc', 'normalization': 'exact_truncation_cdf'}}
        super().__init__(spec, variant=variant, alpha=1.,
                         reference='uniform_physical_action_bounds',
                         boundary='discounted_uniform_absorbing_zero_relative_reward',
                         time_limit='administrative_bootstrap',
                         support=None if support is None else support.metadata, **calibration, **kwargs)
        self.actor, self.transform = deepcopy(actor), deepcopy(transform)
        self.support = deepcopy(support)
        bounds = torch.tensor(spec['action_high']) - torch.tensor(spec['action_low'])
        self.register_buffer('log_uniform', -bounds.log().sum())
        if density_std is not None:
            # Persist width as a buffer, so export/freeze/resume hashes include it.
            self.register_buffer('density_std', torch.tensor(float(density_std), dtype=torch.float64))
        self.seal()

    @torch.no_grad()
    def diagnostics(self, obs, action):
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.semantics.device)
        action = torch.as_tensor(action, dtype=torch.float32, device=self.semantics.device)
        z = self.transform(obs)
        unit = normalize_action(action, self.spec)
        span = (torch.as_tensor(self.spec['action_high'], device=obs.device)
                - torch.as_tensor(self.spec['action_low'], device=obs.device))/2
        distribution = self.actor(z)
        original = distribution.log_prob(unit).sum(-1, keepdim=True) - span.log().sum()
        density = original
        if hasattr(self, 'density_std'):
            if not isinstance(distribution, TruncatedNormal):
                raise TypeError('Width calibration requires a truncated-normal BC density.')
            widened = TruncatedNormal(distribution.loc, torch.ones_like(distribution.scale)*self.density_std.to(unit.dtype),
                                      low=distribution.low, high=distribution.high, eps=distribution.eps)
            density = widened.log_prob(unit).sum(-1, keepdim=True) - span.log().sum()
        if self.support is None:
            weight, distance = torch.ones_like(original), torch.zeros_like(original)
            calibrated = density
        else:
            weight, distance = self.support(z)
            # log(0)=-inf is intentional: endpoints are exact densities.
            calibrated = torch.logaddexp(weight.log()+original,
                                         torch.log1p(-weight)+self.log_uniform)
        result = {'bc_log_density': original, 'calibrated_log_density': calibrated,
                'relative_reward_unscaled': calibrated-self.log_uniform,
                'support_weight': weight, 'support_distance': distance,
                'action_mse': (unit-distribution.mean).square().mean(1, keepdim=True)}
        if hasattr(self, 'density_std'):
            result['density_std'] = torch.ones_like(original)*self.density_std.to(unit.dtype)
        return result

    def raw_reward(self, obs, action, next_obs, terminated, env_reward):
        # Failure transitions receive their real (s,a) score; the future
        # absorbing state has zero relative reward. No extra terminal penalty.
        return self.diagnostics(obs, action)['relative_reward_unscaled']

    def export_metadata(self):
        return json.loads(bytes(self.semantics.cpu().tolist()).decode())


class IQRecoveredReward(FixedReward):
    def __init__(self, actor, critic, transform, spec, gamma, temperature,
                 mc_samples=8, mc_seed=2718, mc_mode="fixed", **kwargs):
        if mc_samples < 1 or mc_mode not in ("fixed", "resample") or temperature <= 0:
            raise ValueError("Invalid IQ temperature or Monte Carlo configuration.")
        super().__init__(spec, gamma=gamma, temperature=temperature, mc_samples=mc_samples,
                         mc_seed=mc_seed, mc_mode=mc_mode, **kwargs)
        self.actor, self.critic, self.transform = deepcopy(actor), deepcopy(critic), deepcopy(transform)
        self.gamma, self.temperature = gamma, temperature
        self.mc_samples, self.mc_mode = mc_samples, mc_mode
        self.generator = torch.Generator(device="cpu").manual_seed(mc_seed)
        self.register_buffer("noise_bank", torch.randn(mc_samples, len(spec["action_low"]),
                                                       generator=self.generator))
        self.seal()

    def raw_reward(self, obs, action, next_obs, terminated, env_reward):
        q = self.critic(self.transform(obs), normalize_action(action, self.spec))
        # Never query a value on true-terminal observations (possibly undefined).
        active = ~terminated.bool().reshape(-1)
        result = q.clone()
        if active.any():
            nxt = self.transform(next_obs[active])
            batch, dim = nxt.shape
            expanded = nxt[:, None, :].expand(batch, self.mc_samples, dim).reshape(-1, dim)
            if self.mc_mode == "fixed":
                noise = self.noise_bank[None].expand(batch, -1, -1).reshape(batch * self.mc_samples, -1)
            else:
                noise = torch.randn(batch * self.mc_samples, self.noise_bank.shape[1],
                                    generator=self.generator).to(obs.device)
            a, lp, _ = self.actor.sample(expanded, noise=noise)
            # IQ is learned in normalized [-1,1] action coordinates throughout.
            soft = self.critic(expanded, a) - self.temperature * lp
            value = soft.reshape(batch, self.mc_samples, 1).mean(1)
            result[active] -= self.gamma * value
        return result

    def export_metadata(self):
        metadata = json.loads(bytes(self.semantics.cpu().tolist()).decode())
        metadata.update({
            "equation": "r(s,a,s') = Q(s,a) - gamma * (1-terminated) * V(s')",
            "action_measure": "normalized_minus1_plus1",
            "time_limit": "administrative_bootstrap",
            "true_terminal": "no_bootstrap",
            "value_estimator": "mean_k[Q(s,a_k)-temperature*log_pi(a_k|s)]",
        })
        return metadata


class OracleReward(FixedReward):
    def __init__(self, spec, **kwargs):
        super().__init__(spec, **kwargs)
        self.seal()

    def raw_reward(self, obs, action, next_obs, terminated, env_reward):
        if env_reward is None:
            raise ValueError("Oracle reward requires environment rewards.")
        return torch.as_tensor(env_reward, device=obs.device, dtype=torch.float32).reshape(-1, 1)


class RandomReward(FixedReward):
    def __init__(self, spec, seed=0, **kwargs):
        super().__init__(spec, seed=seed, **kwargs)
        generator = torch.Generator().manual_seed(seed)
        dim = spec["obs_dim"] + len(spec["action_low"])
        self.register_buffer("weights", torch.randn(dim, 1, generator=generator) / dim ** 0.5)
        self.seal()

    def raw_reward(self, obs, action, next_obs, terminated, env_reward):
        features = torch.cat([obs, normalize_action(action, self.spec)], dim=-1)
        return torch.tanh(features @ self.weights)


def read_pretrained(path, spec, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("format_version") != 1 or payload["env_spec"] != spec:
        raise ValueError("Reward checkpoint format or environment does not match this run.")
    actor = actor_from_config(payload["kind"], spec, payload["model_config"]).to(device)
    actor.load_state_dict(payload["actor"], strict=True)
    transform = ObservationTransform(spec["obs_dim"]).to(device)
    transform.load_state_dict(payload["transform"], strict=True)
    critic = None
    if payload["kind"] == "iq":
        critic = critic_from_config(spec, payload["model_config"]).to(device)
        critic.load_state_dict(payload["critic"], strict=True)
    actor.eval()
    return payload, actor, critic, transform


def build_reward(cfg, spec):
    options = {"scale": cfg.reward.scale, "clip": cfg.reward.clip}
    kind = cfg.reward.kind
    if kind == 'bc_ensemble':
        from .ensemble import load_ensemble
        if not cfg.reward.checkpoint or cfg.reward.get('bc_variant') != 'C1' or not 0 < cfg.gamma < 1:
            raise ValueError('Ensemble reward requires a checkpoint, C1 boundary and 0 < gamma < 1.')
        width = cfg.reward.get('bc_density_std')
        if width is None:
            raise ValueError('Ensemble reward requires an explicit bc_density_std.')
        payload, reward = load_ensemble(cfg.reward.checkpoint, spec, cfg.device, width, **options)
        if payload['data']['quality'] == 'smoke_random' and not cfg.demos.allow_smoke:
            raise ValueError('Smoke reward checkpoint requires demos.allow_smoke=true.')
    elif kind == "oracle":
        reward = OracleReward(spec, **options)
    elif kind == "random":
        reward = RandomReward(spec, seed=cfg.seed, **options)
    else:
        if kind not in ("bc", "iq") or not cfg.reward.checkpoint:
            raise ValueError("reward.kind must be bc/iq/oracle/random; bc/iq require reward.checkpoint.")
        payload, actor, critic, transform = read_pretrained(cfg.reward.checkpoint, spec, cfg.device)
        if payload["kind"] != kind:
            raise ValueError("Cannot relabel a BC checkpoint as IQ (or vice versa).")
        if payload["data"]["quality"] == "smoke_random" and not cfg.demos.allow_smoke:
            raise ValueError("Smoke reward checkpoint requires demos.allow_smoke=true.")
        if kind == "bc":
            if payload.get("pretraining_method", {}).get("bc_objective") == "mse":
                raise ValueError("Pure MSE BC has no trained density; do not use its unused variance head as a reward.")
            variant = cfg.reward.get('bc_variant', 'raw')
            density_std = cfg.reward.get('bc_density_std')
            if density_std is not None and (variant != 'C1' or payload['model_config'].get('bc_fixed_std') is None):
                raise ValueError('bc_density_std requires C1 and an original fixed-std BC checkpoint.')
            if variant == 'raw':
                reward = BCReward(actor, transform, spec, **options)
            else:
                if not 0 < cfg.gamma < 1:
                    raise ValueError('C1/C3 use the discounted continuing convention: 0 < gamma < 1.')
                support = None
                if variant == 'C3':
                    from .data import load_demonstrations
                    from .support import FrozenStateSupport
                    data = load_demonstrations(cfg.demos.path, spec, cfg.demos.count,
                                               cfg.demos.seed, cfg.demos.allow_smoke,
                                               cfg.demos.get('episode_ids'))
                    if data.provenance != payload['data']:
                        raise ValueError('Support calibration must use the exact BC demonstration provenance.')
                    support = FrozenStateSupport.fit(data, transform,
                        exclusion=cfg.reward.support.exclusion,
                        quantile=cfg.reward.support.quantile,
                        multiplier=cfg.reward.support.multiplier)
                reward = BCRelativeReward(actor, transform, spec, variant, support,
                                          density_std=density_std, **options)
        else:
            if cfg.gamma != payload["gamma"]:
                raise ValueError("IQ recovery and downstream RL must use the checkpoint discount.")
            reward = IQRecoveredReward(actor, critic, transform, spec, payload["gamma"],
                                       payload["temperature"], cfg.reward.mc_samples,
                                       cfg.reward.mc_seed, cfg.reward.mc_mode, **options)
    if cfg.reward.get('transform') is not None:
        if kind != 'bc_ensemble':
            raise ValueError('Explicit objective ablations require a BC ensemble bundle.')
        from .recovery import BCObjectiveReward
        reward = BCObjectiveReward(reward, cfg.reward.transform, cfg.reward.scale,
                                   cfg.reward.get('constant'))
    return reward.to(cfg.device)
