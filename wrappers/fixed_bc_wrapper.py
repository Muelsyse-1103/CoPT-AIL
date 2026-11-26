"""Gymnasium boundary for a frozen *native* CoPT discriminator."""
import hashlib
from dataclasses import dataclass
import math

import gymnasium as gym
import numpy as np
import torch

from module.discriminator import ShapedStdDiscriminator


def module_digest(module, exclude_prefixes=()):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        if name.startswith(exclude_prefixes):
            continue
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def freeze_bc_reward(actor, per_action_dim=True):
    action_dim = actor.policy[-1].out_features // 2
    reward = ShapedStdDiscriminator.from_actor(actor, scale=1 / action_dim if per_action_dim else 1.)
    reward.requires_grad_(False)
    reward.eval()
    reward._fixed_bc_log_std_bounds = tuple(reward.log_std_bounds)
    reward._fixed_bc_distribution = reward.distribution_settings()
    return reward


def assert_frozen(reward, digest, scale):
    if (reward.training or any(p.requires_grad for p in reward.parameters())
            or module_digest(reward) != digest or reward.scale != scale
            or tuple(reward.log_std_bounds) != reward._fixed_bc_log_std_bounds
            or reward.distribution_settings() != reward._fixed_bc_distribution):
        raise RuntimeError('Fixed CoPT reward was modified')


class UnitActions(gym.ActionWrapper):
    """Gymnasium version of CoPT's affine action wrapper; states stay raw."""
    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Box(-1., 1., env.action_space.shape, dtype=np.float32)

    def action(self, action):
        low, high = self.env.action_space.low, self.env.action_space.high
        unit = np.clip(np.asarray(action), -1., 1.)
        return (low + (unit + 1) * (high - low) / 2).astype(self.env.action_space.dtype)


def make_bc_env(cfg):
    from omegaconf import OmegaConf
    kwargs = OmegaConf.to_container(cfg.env.kwargs, resolve=True)
    env = gym.make(cfg.env.id, max_episode_steps=int(cfg.env.max_episode_steps), **kwargs)
    return UnitActions(env)


def environment_spec(cfg, env):
    from omegaconf import OmegaConf
    physical = env.env.action_space
    return {'env_id': cfg.env.id, 'env_kwargs': OmegaConf.to_container(cfg.env.kwargs, resolve=True),
            'max_episode_steps': int(cfg.env.max_episode_steps),
            'obs_dim': env.observation_space.shape[0],
            'action_low': physical.low.tolist(), 'action_high': physical.high.tolist()}


@dataclass(frozen=True)
class RewardTransform:
    """An explicit episodic-objective ablation, outside the frozen network."""
    mode: str = 'raw'
    offset: float = 0.
    constant: float | None = None
    scale: float = 1.

    def __post_init__(self):
        if self.mode not in ('raw', 'offset', 'constant'):
            raise ValueError('reward.mode must be raw, offset, or constant')
        if not math.isfinite(self.offset):
            raise ValueError('Reward offset must be finite')
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError('Reward scale must be finite and positive')
        if self.mode != 'offset' and self.offset != 0:
            raise ValueError('Only offset mode accepts a reward offset')
        if self.mode == 'constant':
            if self.constant is None or not math.isfinite(self.constant):
                raise ValueError('Constant mode requires a finite reward.constant')
        elif self.constant is not None:
            raise ValueError('Only constant mode accepts reward.constant')

    def __call__(self, raw):
        if self.mode == 'constant':
            return self.scale * self.constant
        return self.scale * (raw + self.offset if self.mode == 'offset' else raw)


def reward_transform(cfg):
    from omegaconf import OmegaConf
    return RewardTransform(str(OmegaConf.select(cfg, 'reward.mode', default='raw')),
                           float(OmegaConf.select(cfg, 'reward.offset', default=0.)),
                           OmegaConf.select(cfg, 'reward.constant'),
                           float(OmegaConf.select(cfg, 'reward.scale', default=1.)))


class FixedBCRewardWrapper(gym.Wrapper):
    def __init__(self, env, reward, transform=None, gamma=.99):
        super().__init__(env)
        if reward.training or any(p.requires_grad for p in reward.parameters()):
            raise ValueError('Freeze and eval the CoPT reward before wrapping')
        self.reward_model = reward
        self.device = next(reward.parameters()).device
        self.previous_obs = None
        self.transform = transform or RewardTransform()
        self.gamma = float(gamma)
        if not 0 < self.gamma <= 1:
            raise ValueError('gamma must be in (0, 1]')

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.previous_obs = np.array(obs, copy=True)
        self.totals = dict(length=0, true_return=0., raw_return=0., learning_return=0.,
                           discounted_raw_return=0., discounted_learning_return=0.,
                           saturated_actions=0, action_components=0)
        return obs, info

    def step(self, action):
        if self.previous_obs is None:
            raise RuntimeError('Call reset before step')
        action = np.clip(np.asarray(action), -1., 1.).astype(np.float32)
        # Reward uses the state/action actually executed, before reset or step.
        with torch.no_grad():
            obs_tensor = torch.as_tensor(self.previous_obs, dtype=torch.float32, device=self.device)[None]
            action_tensor = torch.as_tensor(action, dtype=torch.float32, device=self.device)[None]
            learned = self.reward_model(obs_tensor, action_tensor).item()
        if not np.isfinite(learned):
            raise FloatingPointError('Nonfinite native BC reward')
        obs, true_reward, terminated, truncated, info = self.env.step(action)
        transformed = self.transform(learned)
        if not np.isfinite(transformed):
            raise FloatingPointError('Nonfinite transformed reward')
        totals = self.totals
        discount = self.gamma ** totals['length']
        totals['length'] += 1
        totals['true_return'] += float(true_reward)
        totals['raw_return'] += learned
        totals['learning_return'] += transformed
        totals['discounted_raw_return'] += discount * learned
        totals['discounted_learning_return'] += discount * transformed
        totals['saturated_actions'] += int(np.count_nonzero(np.abs(action) >= .99))
        totals['action_components'] += action.size
        self.previous_obs = None if terminated or truncated else np.array(obs, copy=True)
        info = dict(info, true_reward=float(true_reward), fixed_bc_reward=learned,
                    learning_reward=float(transformed))
        if terminated or truncated:
            info['fixed_bc_episode'] = dict(totals, terminated=bool(terminated), truncated=bool(truncated),
                action_saturation_fraction=totals['saturated_actions'] / totals['action_components'])
        # Environment boundaries are preserved, including TimeLimit truncation.
        return obs, transformed, terminated, truncated, info
