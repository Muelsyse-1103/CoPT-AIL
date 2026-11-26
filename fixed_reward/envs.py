import gymnasium as gym
import numpy as np
from omegaconf import OmegaConf
from stable_baselines3.common.vec_env import VecEnvWrapper


def make_env(cfg):
    return gym.make(cfg.env.id, max_episode_steps=int(cfg.env.max_episode_steps),
                    **OmegaConf.to_container(cfg.env.kwargs, resolve=True))


def environment_spec(cfg):
    env = make_env(cfg)
    try:
        if not isinstance(env.action_space, gym.spaces.Box) or len(env.action_space.shape) != 1:
            raise ValueError("This pipeline requires continuous vector actions.")
        if len(env.observation_space.shape) != 1:
            raise ValueError("This pipeline requires vector observations.")
        low, high = env.action_space.low, env.action_space.high
        if not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(high <= low):
            raise ValueError("Finite nonempty action bounds are required.")
        return {"env_id": cfg.env.id, "env_kwargs": OmegaConf.to_container(cfg.env.kwargs, resolve=True),
                "max_episode_steps": int(cfg.env.max_episode_steps),
                "obs_dim": int(env.observation_space.shape[0]),
                "action_low": low.tolist(), "action_high": high.tolist()}
    finally:
        env.close()


class FixedRewardWrapper(gym.Wrapper):
    """Runs before SB3 autoreset, so next_obs is the actual final observation."""
    def __init__(self, env, reward_model):
        super().__init__(env)
        self.reward_model = reward_model
        self.obs = None
        self.true_return = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.obs, self.true_return = obs.copy(), 0.0
        return obs, info

    def step(self, action):
        if self.obs is None:
            raise RuntimeError("reset() must precede step().")
        action = np.clip(np.asarray(action), self.action_space.low, self.action_space.high)
        next_obs, true_reward, terminated, truncated, info = self.env.step(action)
        reward = self.reward_model.reward(self.obs[None], action[None], next_obs[None],
                                          np.array([[terminated]]), [[true_reward]]).item()
        self.true_return += float(true_reward)
        info = dict(info, environment_reward=float(true_reward), learned_reward=reward)
        if terminated or truncated:
            info["true_episode_return"] = self.true_return
        self.obs = next_obs.copy()
        return next_obs, reward, terminated, truncated, info


class FixedRewardVecWrapper(VecEnvWrapper):
    """Batch frozen reward in the learner, keeping simulator workers GPU-free."""
    def __init__(self, venv, reward_model):
        super().__init__(venv)
        self.reward_model = reward_model
        self.obs = self.actions = None
        self.true_returns = np.zeros(self.num_envs, dtype=np.float64)

    def reset(self):
        self.obs = self.venv.reset().copy()
        self.true_returns.fill(0)
        return self.obs.copy()

    def step_async(self, actions):
        self.actions = np.clip(np.asarray(actions), self.action_space.low, self.action_space.high).copy()
        self.venv.step_async(self.actions)

    def step_wait(self):
        if self.obs is None:
            raise RuntimeError("reset() must precede step()")
        obs, true_rewards, dones, infos = self.venv.step_wait()
        next_obs = obs.copy()
        terminated = np.zeros((self.num_envs, 1), dtype=bool)
        for index, done in enumerate(dones):
            if done:
                # VecEnv already autoreset: the reward needs the final observation.
                next_obs[index] = infos[index]['terminal_observation']
                terminated[index, 0] = not infos[index].get('TimeLimit.truncated', False)
        learned = self.reward_model.reward(self.obs, self.actions, next_obs, terminated,
                                          np.asarray(true_rewards).reshape(-1, 1))
        learned = learned.cpu().numpy().reshape(-1)
        self.true_returns += true_rewards
        for index, info in enumerate(infos):
            info['environment_reward'] = float(true_rewards[index])
            info['learned_reward'] = float(learned[index])
            if dones[index]:
                info['true_episode_return'] = float(self.true_returns[index])
                self.true_returns[index] = 0
        self.obs = obs.copy()
        return obs, learned, dones, infos
