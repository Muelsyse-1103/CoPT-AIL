import math
import re

import numpy as np
import torch
from torch import autograd
import torch.nn.functional as F
from torch import nn
from torch import distributions as pyd
from torch.autograd import Variable, grad
from torch.distributions.utils import _standard_normal
from torch.distributions import Distribution, constraints


def tanh_log_abs_det_jacobian(value):
    """Stable log(1 - tanh(value)**2), including saturated float32 values."""
    return 2.0 * (math.log(2.0) - value - F.softplus(-2.0 * value))


def sample_squashed_gaussian(mean, log_std, noise=None):
    """Keep pre-tanh samples so entropy gradients survive action saturation."""
    noise = torch.randn_like(mean) if noise is None else noise
    latent = mean + log_std.exp() * noise
    base = -.5 * (noise.square() + 2 * log_std + math.log(2 * math.pi))
    log_prob = (base - tanh_log_abs_det_jacobian(latent)).sum(-1, keepdim=True)
    return latent.tanh(), log_prob, mean.tanh()

class TruncatedNormal(pyd.Normal):
	def __init__(self, loc, scale, low=-1.0, high=1.0, eps=1e-6):
		super().__init__(loc, scale, validate_args=False)
		self.low = low
		self.high = high
		self.eps = eps

	def _clamp(self, x):
		clamped_x = torch.clamp(x, self.low + self.eps, self.high - self.eps)
		x = x - x.detach() + clamped_x.detach()
		return x

	def sample(self, sample_shape=torch.Size()):
		with torch.no_grad():
			return self.rsample(sample_shape)

	@staticmethod
	def _phi(z):  # 标准正态 CDF
		return 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))


	@staticmethod
	def _phi_inv(u):  # 标准正态 逆CDF
		return math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)


	def rsample(self, sample_shape=torch.Size()):
		shape = self._extended_shape(sample_shape)
		loc = self.loc.expand(shape)
		scale = self.scale.expand(shape)
		alpha = (self.low - loc) / scale
		beta = (self.high - loc) / scale
		ua, ub = self._phi(alpha), self._phi(beta)
		u = torch.rand_like(loc).clamp_(self.eps, 1 - self.eps)
		u = ua + (ub - ua) * u
		z = self._phi_inv(u)
		return loc + scale * z  # 可重参数化


	def log_prob(self, value):
		value = value.clamp(self.low + self.eps, self.high - self.eps)
		base = super().log_prob(value)
		alpha = (self.low - self.loc) / self.scale
		beta = (self.high - self.loc) / self.scale
		Z = self._phi(beta) - self._phi(alpha)
		return base - torch.log(Z.clamp_min(self.eps))

class TanhTransform(torch.distributions.transforms.Transform):
	domain = constraints.real
	codomain = constraints.interval(-1.0, 1.0)
	bijective = True
	sign = +1

	def __init__(self, cache_size=1):
		super().__init__(cache_size=cache_size)

	@staticmethod
	def atanh(y):
		return 0.5 * (torch.log1p(y) - torch.log1p(-y))

	def _call(self, x):
		return x.tanh()

	def _inverse(self, y):
		return self.atanh(y)

	def log_abs_det_jacobian(self, x, y):
		return tanh_log_abs_det_jacobian(x)

class TanhSquashedNormal(Distribution):
	arg_constraints = {
		"loc": constraints.real,
		"scale": constraints.positive
	}
	support = constraints.interval(-1.0, 1.0)
	has_rsample = True

	def __init__(self, loc, scale, eps=1e-6, validate_args=False):
		super().__init__(batch_shape=torch.Size(), validate_args=validate_args)
		self.loc   = loc
		self.scale = scale
		self.eps   = eps
		self._normal = torch.distributions.Normal(loc, scale)
		self._tanh = TanhTransform(cache_size=1)

	def _extended_shape(self, sample_shape=torch.Size()):
		return sample_shape + self.loc.shape

	def rsample(self, sample_shape=torch.Size()):
		x = self._normal.rsample(sample_shape)     # Z
		return torch.tanh(x)                       # Y

	@torch.no_grad()
	def sample(self, sample_shape=torch.Size()):
		x = self._normal.sample(sample_shape)
		return torch.tanh(x)

	def log_prob(self, value, sum_last_dim=False):
		v_clamped = torch.clamp(value, -1.0 + self.eps, 1.0 - self.eps)
		v = value + (v_clamped - value).detach()

		x = TanhTransform.atanh(v)  # z = atanh(y)

		base_log_prob = self._normal.log_prob(x)

		log_abs_det = 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))
		lp = base_log_prob - log_abs_det

		if sum_last_dim:
			return lp.sum(dim=-1)
		return lp

	@property
	def mean(self):
		return torch.tanh(self.loc)

	@property
	def mode(self):
		return torch.tanh(self.loc)


class Actor(nn.Module):
	def __init__(self, repr_dim, action_dim, feature_dim, hidden_dim):
		super().__init__()

		self.trunk = nn.Sequential(nn.Linear(repr_dim, feature_dim),
								   nn.LayerNorm(feature_dim), nn.Tanh())

		self.policy = nn.Sequential(nn.Linear(feature_dim, hidden_dim),
									nn.ReLU(inplace=True),
									nn.Linear(hidden_dim, hidden_dim),
									nn.ReLU(inplace=True),
									nn.Linear(hidden_dim, action_dim))
		self.apply(weight_init)

	def forward(self, obs, std=0.2):
		h = self.trunk(obs)

		mu = self.policy(h)
		mu = torch.tanh(mu)
		std = torch.ones_like(mu) * std

		dist = TruncatedNormal(mu, std)
		return dist

	def act(self, obs, std=0.2):
		dist = self.forward(obs, std)
		return dist.sample()

	def sample(self, obs, std=0.2):
		dist = self.forward(obs, std)
		action = dist.rsample()
		log_prob = dist.log_prob(action).sum(-1, keepdim=True)
		return action, log_prob, dist.mean

	def log_prob(self, obs, action, std=0.2):
		dist = self.forward(obs, std)
		log_prob = dist.log_prob(action).sum(-1, keepdim=True)
		return log_prob

class ActorStd(nn.Module):
	def __init__(self, repr_dim, action_dim, feature_dim, hidden_dim, log_std_bounds=(-5, 2),
				 action_distribution='truncated', std_parameterization='tanh',
				 fixed_std=None, initial_std=None):
		super().__init__()
		if action_distribution not in ('truncated', 'squashed'):
			raise ValueError('action_distribution must be truncated or squashed')
		if std_parameterization not in ('tanh', 'clamp'):
			raise ValueError('std_parameterization must be tanh or clamp')
		if len(log_std_bounds) != 2 or not all(math.isfinite(float(v)) for v in log_std_bounds) or log_std_bounds[0] >= log_std_bounds[1]:
			raise ValueError('log_std_bounds must be finite and increasing')
		for value in (fixed_std, initial_std):
			if value is not None and (not math.isfinite(float(value)) or value <= 0):
				raise ValueError('fixed_std and initial_std must be finite and positive')
		self.action_distribution = action_distribution
		self.std_parameterization = std_parameterization
		self.fixed_std = None if fixed_std is None else float(fixed_std)

		self.trunk = nn.Sequential(nn.Linear(repr_dim, feature_dim),
								   nn.LayerNorm(feature_dim), nn.Tanh())

		self.policy = nn.Sequential(nn.Linear(feature_dim, hidden_dim),
									nn.ReLU(inplace=True),
									nn.Linear(hidden_dim, hidden_dim),
									nn.ReLU(inplace=True),
									nn.Linear(hidden_dim, 2 * action_dim))
		self.apply(weight_init)
		self.log_std_bounds = log_std_bounds
		self.std = None
		if initial_std is not None:
			initial_log = math.log(initial_std)
			lower, upper = log_std_bounds
			if not lower < initial_log < upper:
				raise ValueError('initial_std must lie strictly inside log_std_bounds')
			if std_parameterization == 'tanh':
				initial_log = math.atanh(2 * (initial_log - lower) / (upper - lower) - 1)
			with torch.no_grad():
				self.policy[-1].weight[action_dim:].zero_()
				self.policy[-1].bias[action_dim:].fill_(initial_log)

	def distribution_settings(self):
		"""Non-tensor settings must accompany state_dicts and frozen rewards."""
		return dict(action_distribution=getattr(self, 'action_distribution', 'truncated'),
			std_parameterization=getattr(self, 'std_parameterization', 'tanh'),
			fixed_std=getattr(self, 'fixed_std', None), log_std_bounds=list(self.log_std_bounds))

	def architecture_settings(self):
		return dict(obs_dim=self.trunk[0].in_features, action_dim=self.policy[-1].out_features // 2,
			feature_dim=self.trunk[0].out_features, hidden_dim=self.policy[0].out_features)

	def set_observation_stats(self, mean, std):
		device = next(self.parameters()).device
		mean, std = [torch.as_tensor(v, dtype=torch.float32, device=device).detach().clone() for v in (mean, std)]
		if (mean.shape != (self.trunk[0].in_features,) or std.shape != mean.shape
				or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std > 0).all()):
			raise ValueError('Invalid frozen BC observation statistics')
		if hasattr(self, 'observation_mean'):
			self.observation_mean.copy_(mean)
			self.observation_std.copy_(std)
		else:
			self.register_buffer('observation_mean', mean)
			self.register_buffer('observation_std', std)

	def observation_settings(self):
		if not hasattr(self, 'observation_mean'):
			return dict(mode='raw')
		return dict(mode='standardized', mean=self.observation_mean.cpu().tolist(), std=self.observation_std.cpu().tolist())

	def transform_observation(self, obs):
		if hasattr(self, 'observation_mean'):
			return (obs - self.observation_mean) / self.observation_std
		return obs

	def params(self, obs):
		mu, log_std = self.policy(self.trunk(self.transform_observation(obs))).chunk(2, dim=-1)
		if getattr(self, 'fixed_std', None) is not None:
			log_std = torch.full_like(log_std, math.log(self.fixed_std))
		elif getattr(self, 'std_parameterization', 'tanh') == 'clamp':
			log_std = log_std.clamp(*self.log_std_bounds)
		else:
			lower, upper = self.log_std_bounds
			log_std = lower + .5 * (upper - lower) * (log_std.tanh() + 1)
		return mu, log_std

	def forward(self, obs):
		mu, log_std = self.params(obs)
		std = log_std.exp()
		self.std = std.mean().item()
		if getattr(self, 'action_distribution', 'truncated') == 'squashed':
			return TanhSquashedNormal(mu, std)
		return TruncatedNormal(mu.tanh(), std)

	def act(self, obs):
		dist = self.forward(obs)
		return dist.sample()

	def sample(self, obs, noise=None):
		if getattr(self, 'action_distribution', 'truncated') == 'squashed':
			mean, log_std = self.params(obs)
			self.std = log_std.exp().mean().item()
			return sample_squashed_gaussian(mean, log_std, noise)
		if noise is not None:
			raise ValueError('Explicit Gaussian noise requires a squashed actor')
		dist = self.forward(obs)
		action = dist.rsample()
		log_prob = dist.log_prob(action).sum(-1, keepdim=True)
		return action, log_prob, dist.mean

	def log_prob(self, obs, action):
		if getattr(self, 'action_distribution', 'truncated') == 'squashed':
			mean, log_std = self.params(obs)
			self.std = log_std.exp().mean().item()
			latent = torch.atanh(action.clamp(-1 + 1e-6, 1 - 1e-6))
			noise = (latent - mean) / log_std.exp()
			base = -.5 * (noise.square() + 2 * log_std + math.log(2 * math.pi))
			return (base - tanh_log_abs_det_jacobian(latent)).sum(-1, keepdim=True)
		dist = self.forward(obs)
		log_prob = dist.log_prob(action).sum(-1, keepdim=True)
		return log_prob

	def deterministic(self, obs):
		return self.params(obs)[0].tanh()

	def grad_pen(self, obs1, action1, obs2, action2, lambda_=1.):
		left, right = torch.cat((obs1, action1), -1), torch.cat((obs2, action2), -1)
		weight = torch.rand(len(left), 1, device=left.device)
		mixed = (weight * left + (1 - weight) * right).detach().requires_grad_(True)
		state, action = mixed.split((obs1.shape[-1], action1.shape[-1]), dim=-1)
		score = self.log_prob(state, action)
		gradient, = torch.autograd.grad(score, mixed, torch.ones_like(score), create_graph=True)
		return lambda_ * (gradient.norm(2, dim=-1) - 1).square().mean()

	@staticmethod
	def atanh(x, eps=1e-6):
		x = x.clamp(-1+eps, 1-eps)
		return 0.5 * (x.log1p() - (-x).log1p())

	def pre_tanh_params(self, obs):
		h = self.trunk(self.transform_observation(obs))
		mu, log_std = self.policy(h).chunk(2, dim=-1)
		log_std_min, log_std_max = self.log_std_bounds
		log_std = torch.clamp(log_std, log_std_min, log_std_max)
		return mu, log_std

	def bc_loss(self, obs, action, pre_mse_coef=0.1):
		"""CoPT BC objective shared by the native and fixed-reward trainers."""
		action = action.clamp(-1 + 1e-5, 1 - 1e-5)
		mu, _ = self.pre_tanh_params(obs)
		nll = -self.log_prob(obs, action).mean()
		pre_mse = F.mse_loss(mu, self.atanh(action))
		return nll + pre_mse_coef * pre_mse, {"nll": nll, "pre_mse": pre_mse}


def weight_init(m):
	if isinstance(m, nn.Linear):
		nn.init.orthogonal_(m.weight.data)
		if hasattr(m.bias, 'data'):
			m.bias.data.fill_(0.0)
	elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
		gain = nn.init.calculate_gain('relu')
		nn.init.orthogonal_(m.weight.data, gain)
		if hasattr(m.bias, 'data'):
			m.bias.data.fill_(0.0)


class Critic(nn.Module):
	def __init__(self, repr_dim, action_dim, feature_dim, hidden_dim):
		super().__init__()

		self.trunk = nn.Sequential(nn.Linear(repr_dim, feature_dim),
								   nn.LayerNorm(feature_dim), nn.Tanh())

		self.Q1 = nn.Sequential(
			nn.Linear(feature_dim + action_dim, hidden_dim),
			nn.ReLU(inplace=True), nn.Linear(hidden_dim, hidden_dim),
			nn.ReLU(inplace=True), nn.Linear(hidden_dim, 1))

		self.Q2 = nn.Sequential(
			nn.Linear(feature_dim + action_dim, hidden_dim),
			nn.ReLU(inplace=True), nn.Linear(hidden_dim, hidden_dim),
			nn.ReLU(inplace=True), nn.Linear(hidden_dim, 1))

		self.apply(weight_init)

	def forward(self, obs, action, min=True):
		h = self.trunk(obs)
		h_action = torch.cat([h, action], dim=-1)
		q1 = self.Q1(h_action)
		q2 = self.Q2(h_action)
		if min:
			return torch.min(q1, q2)
		return q1, q2


