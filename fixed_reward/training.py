import json
import math
from functools import partial
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from .data import file_sha256, load_demonstrations
from .envs import FixedRewardWrapper, FixedRewardVecWrapper, environment_spec, make_env
from .evaluation import evaluate_policy
from .rewards import build_reward, module_digest
from .runtime import (append_json, atomic_torch_save, create_run, finish_run, setup,
                      write_json)


ALGORITHMS = {"ppo": PPO, "sac": SAC, "td3": TD3}


def build_training_env(cfg, reward):
    backend = cfg.rl.get('vec_env', 'dummy')
    if backend == 'dummy':
        return DummyVecEnv([lambda: Monitor(FixedRewardWrapper(make_env(cfg), reward))
                            for _ in range(int(cfg.rl.n_envs))])
    if backend == 'subproc':
        # Only the config and simulator factory are serialized. Reward and CUDA
        # stay in this process; one forward pass serves all environment workers.
        raw = SubprocVecEnv([partial(make_env, cfg) for _ in range(int(cfg.rl.n_envs))],
                           start_method='spawn')
        return VecMonitor(FixedRewardVecWrapper(raw, reward))
    raise ValueError('rl.vec_env must be dummy or subproc')


def build_rl(cfg, env):
    policy_options = dict(cfg.rl.get('policy_kwargs', {}))
    if set(policy_options) - {'log_std_init'}:
        raise ValueError('rl.policy_kwargs currently supports only log_std_init.')
    if policy_options and (cfg.algo != 'ppo' or not math.isfinite(float(policy_options['log_std_init']))):
        raise ValueError('Finite log_std_init is supported only for PPO.')
    common = dict(policy="MlpPolicy", env=env, gamma=cfg.gamma, device=cfg.device,
                  seed=int(cfg.seed), learning_rate=cfg.rl.learning_rate,
                  batch_size=cfg.rl.batch_size, verbose=0,
                  policy_kwargs={"net_arch": [cfg.model.hidden_dim] * cfg.model.hidden_depth, **policy_options})
    if cfg.algo == "ppo":
        if cfg.rl.ppo.ent_coef != 0:
            raise ValueError("This non-soft PPO experiment requires rl.ppo.ent_coef=0.")
        return PPO(**common, **OmegaConf.to_container(cfg.rl.ppo))
    if cfg.algo == "sac":
        sac_options = OmegaConf.to_container(cfg.rl.sac)
        stable_log_prob = sac_options.pop('stable_log_prob', False)
        ent_coef = sac_options.get("ent_coef")
        if not isinstance(ent_coef, (int, float)) or not math.isfinite(float(ent_coef)) or float(ent_coef) <= 0:
            raise ValueError("Soft SAC requires a finite positive fixed rl.sac.ent_coef")
        if sac_options.get("target_entropy") is None:
            sac_options["target_entropy"] = "auto"
        if stable_log_prob:
            from module.sb3_policies import StableSACPolicy
            common['policy'] = StableSACPolicy
        return SAC(**common, **sac_options)
    if cfg.algo == "td3":
        options = OmegaConf.to_container(cfg.rl.td3)
        noise_std = options.pop("noise_std")
        dim = env.action_space.shape[0]
        noise = NormalActionNoise(np.zeros(dim), noise_std * np.ones(dim))
        return TD3(**common, **options, action_noise=noise)
    raise ValueError("algo must be ppo, sac, or td3.")


def experiment_signature(cfg, spec, reward):
    result = {"env_spec": spec, "algo": cfg.algo, "gamma": float(cfg.gamma),
            "reward_digest": module_digest(reward), "reward_kind": cfg.reward.kind,
            "reward_semantics": json.loads(bytes(reward.semantics.cpu().tolist()).decode()),
            "n_envs": int(cfg.rl.n_envs), "model": OmegaConf.to_container(cfg.model),
            "learning_rate": float(cfg.rl.learning_rate), "batch_size": int(cfg.rl.batch_size),
            "algo_config": OmegaConf.to_container(cfg.rl[cfg.algo])}
    # Preserve legacy signatures when no extra policy options are supplied.
    if cfg.rl.get('policy_kwargs'):
        result['policy_kwargs'] = OmegaConf.to_container(cfg.rl.policy_kwargs)
    if cfg.rl.get('critic_warmup') is not None:
        result['critic_warmup'] = OmegaConf.to_container(cfg.rl.critic_warmup)
    if cfg.rl.get('vec_env', 'dummy') != 'dummy':
        result['vec_env'] = cfg.rl.vec_env
    return result


def save_bundle(model, prefix, signature, reward):
    prefix = Path(prefix)
    reward.assert_frozen()
    model.save(str(prefix) + ".zip")
    state = {"torch_rng": torch.get_rng_state(),
             "numpy_rng": {"name": np.random.get_state()[0],
                           "keys": np.random.get_state()[1].tolist(),
                           "pos": np.random.get_state()[2],
                           "has_gauss": np.random.get_state()[3],
                           "cached_gauss": np.random.get_state()[4]}}
    if torch.cuda.is_available():
        state["cuda_rng"] = torch.cuda.get_rng_state_all()
    if hasattr(reward, "generator"):
        state["reward_rng"] = reward.generator.get_state()
    atomic_torch_save(str(prefix) + ".rng.pt", state)
    metadata = {"signature": signature, "timesteps": int(model.num_timesteps),
                "policy_sha256": file_sha256(str(prefix) + ".zip"),
                "resume_semantics": "optimizer/replay/RNG restored; simulator restarts at reset"}
    if isinstance(model, (SAC, TD3)):
        model.save_replay_buffer(str(prefix) + ".replay.pkl")
        metadata["replay_sha256"] = file_sha256(str(prefix) + ".replay.pkl")
    write_json(str(prefix) + ".meta.json", metadata)


def resume_rl(cfg, env, signature, reward):
    prefix = Path(cfg.rl.resume).with_suffix("")
    metadata = json.loads(Path(str(prefix) + ".meta.json").read_text(encoding="utf-8"))
    if metadata["signature"] != signature:
        raise ValueError("Resume changes the environment, algorithm, or frozen reward.")
    if file_sha256(str(prefix) + ".zip") != metadata["policy_sha256"]:
        raise ValueError("Policy checkpoint hash mismatch.")
    model = ALGORITHMS[cfg.algo].load(str(prefix) + ".zip", env=env, device=cfg.device)
    if isinstance(model, (SAC, TD3)):
        if file_sha256(str(prefix) + ".replay.pkl") != metadata["replay_sha256"]:
            raise ValueError("Replay checkpoint hash mismatch.")
        model.load_replay_buffer(str(prefix) + ".replay.pkl")
    state = torch.load(str(prefix) + ".rng.pt", map_location="cpu", weights_only=True)
    torch.set_rng_state(state["torch_rng"])
    if "cuda_rng" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    rng = state["numpy_rng"]
    np.random.set_state((rng["name"], np.array(rng["keys"], dtype=np.uint32),
                         rng["pos"], rng["has_gauss"], rng["cached_gauss"]))
    if "reward_rng" in state:
        reward.generator.set_state(state["reward_rng"])
    return model


class ResearchCallback(BaseCallback):
    def __init__(self, cfg, output, reward, signature, demos):
        super().__init__()
        self.cfg, self.output, self.reward = cfg, output, reward
        self.signature, self.demos = signature, demos
        self.last_eval = self.last_save = 0
        self.screen_history = []
        self.stop_reason = None
        self.diagnostics = None
        self.stop_file = cfg.rl.get('stop_file')
        self.last_stop_check = -1024

    def evaluate(self):
        self.reward.assert_frozen()
        result = evaluate_policy(self.cfg, lambda obs: self.model.predict(obs, deterministic=True)[0],
                                  self.reward, self.demos)
        # SB3 keeps the policy fixed throughout collection of an entire rollout.
        # Distinct environment timesteps can therefore evaluate the same policy.
        updates = int(self.model._n_updates)
        append_json(self.output / "evaluations.jsonl", {"timesteps": int(self.model.num_timesteps),
                                                      "policy_updates": updates, **result})
        self.last_eval = self.model.num_timesteps
        screen = self.cfg.rl.get('screening', {})
        if screen.get('enabled', False) and self.model.num_timesteps >= screen.after_steps:
            # _n_updates counts PPO epochs (TD3 gradient updates), not rollout
            # rounds; only its change is used to identify a new policy version.
            if (updates > 0 and (not self.screen_history
                    or self.screen_history[-1]['policy_updates'] != updates)):
                self.screen_history.append({'timesteps': int(self.model.num_timesteps),
                                            'policy_updates': updates,
                                            'return': result['true_return_mean'],
                                            'length': float(np.mean(result['episode_lengths']))})
            recent = self.screen_history[-int(screen.evaluations):]
            if len(recent) == screen.evaluations and all(
                    row['return'] < screen.return_below and row['length'] < screen.length_below for row in recent):
                self.stop_reason = 'screening_low_true_return_and_short_episodes'
        return result

    def _on_training_start(self):
        self.last_save = self.model.num_timesteps
        if self.cfg.rl.get('diagnostics', {}).get('enabled', False):
            if not isinstance(self.model, PPO) or self.model.policy.squash_output:
                raise ValueError('Diagnostics currently require ordinary Gaussian MLP PPO.')
            from .diagnostics import PPODiagnostics
            self.diagnostics = PPODiagnostics(self.model, self.output)
        self.evaluate()

    def _on_rollout_start(self):
        if self.diagnostics:
            self.diagnostics.flush_gradients()

    def _on_rollout_end(self):
        if self.diagnostics:
            self.diagnostics.flush_rollout()

    def _on_training_end(self):
        if self.diagnostics:
            self.diagnostics.close()

    def _on_step(self):
        if self.diagnostics:
            self.diagnostics.collect(self.locals)
        for info in self.locals.get("infos", []):
            if "true_episode_return" in info:
                append_json(self.output / "episodes.jsonl",
                            {"timesteps": int(self.num_timesteps),
                             "true_return": float(info["true_episode_return"]),
                             "learned_return": float(info["episode"]["r"]),
                             "length": int(info["episode"]["l"])})
        if self.stop_file and self.num_timesteps - self.last_stop_check >= 1024:
            self.last_stop_check = self.num_timesteps
            if Path(self.stop_file).is_file():
                self.stop_reason = 'requested_stop'
                return False
        if self.num_timesteps - self.last_eval >= self.cfg.eval.interval:
            self.evaluate()
        if self.num_timesteps - self.last_save >= self.cfg.rl.checkpoint_interval:
            save_bundle(self.model, self.output / f"step_{self.num_timesteps}", self.signature, self.reward)
            self.last_save = self.num_timesteps
        return self.stop_reason is None


def train(cfg):
    cfg.stage = "rl"
    setup(cfg)
    if cfg.algo not in ALGORITHMS or cfg.rl.steps < 1 or cfg.rl.n_envs < 1:
        raise ValueError("Select ppo, sac, or td3 and positive training steps/n_envs.")
    if cfg.algo == "ppo" and cfg.rl.ppo.ent_coef != 0:
        raise ValueError("Non-soft PPO requires ent_coef=0, including on resume.")
    if cfg.algo == "sac":
        ent_coef = cfg.rl.sac.ent_coef
        if not isinstance(ent_coef, (int, float)) or not math.isfinite(float(ent_coef)) or float(ent_coef) <= 0:
            raise ValueError("Soft SAC requires a finite positive fixed rl.sac.ent_coef")
        if cfg.reward.kind == "iq" and abs(float(ent_coef) - float(cfg.iq.temperature)) > 1e-12:
            raise ValueError("SAC entropy coefficient must equal iq.temperature for soft-IQ transfer")
    if min(cfg.eval.interval, cfg.rl.checkpoint_interval) < 1:
        raise ValueError("Evaluation and checkpoint intervals must be positive.")
    spec = environment_spec(cfg)
    reward = build_reward(cfg, spec)
    if cfg.algo == 'sac' and cfg.reward.kind == 'iq':
        if abs(float(cfg.iq.temperature) - float(reward.temperature)) > 1e-12:
            raise ValueError('IQ temperature must match the loaded reward checkpoint')
        if reward.scale != 1.0 or reward.clip is not None:
            raise ValueError('Soft-IQ transfer requires reward.scale=1 and reward.clip=null')
    demos = None
    if Path(cfg.demos.path).is_file():
        demos = load_demonstrations(cfg.demos.path, spec, cfg.demos.count, cfg.demos.seed,
                                    cfg.demos.allow_smoke, cfg.demos.get("episode_ids"))
    provenance = None
    if cfg.reward.kind in ("bc", "iq", "bc_ensemble"):
        payload = torch.load(cfg.reward.checkpoint, map_location="cpu", weights_only=True)
        provenance = {"checkpoint": str(Path(cfg.reward.checkpoint).resolve()),
                      "sha256": file_sha256(cfg.reward.checkpoint), "data": payload["data"],
                      "pretraining_steps": payload["step"], "pretraining_env_steps": 0}
        if cfg.reward.kind == 'bc_ensemble':
            provenance.update(member_count=len(payload['members']),
                              total_pretraining_updates=payload['total_pretraining_updates'])
        if demos is not None and demos.provenance != payload["data"]:
            raise ValueError("Evaluation support must use exactly the reward's selected demonstrations.")
    signature = experiment_signature(cfg, spec, reward)
    env = build_training_env(cfg, reward)
    env.seed(int(cfg.seed))
    output = manifest = None
    try:
        model = resume_rl(cfg, env, signature, reward) if cfg.rl.resume else build_rl(cfg, env)
        if model.num_timesteps >= cfg.rl.steps:
            raise ValueError("rl.steps is the total target and must exceed the resumed timestep.")
        initial_policy_digest = module_digest(model.policy)
        reward_parameter_ids = {id(p) for p in reward.parameters()}
        if reward_parameter_ids.intersection(id(p) for p in model.policy.parameters()):
            raise RuntimeError("Reward and RL policy share parameters.")
        output, manifest = create_run(cfg, spec, stage="rl", signature=signature,
                                      reward_provenance=provenance, policy_initialization="fresh" if not cfg.rl.resume else "resume",
                                      evaluation_data=demos.provenance if demos else None,
                                      policy_initial_digest=initial_policy_digest,
                                      resumed_from=cfg.rl.resume, requested_total_timesteps=int(cfg.rl.steps))
        if hasattr(reward, 'export_metadata'):
            write_json(output/'reward_calibration.json', reward.export_metadata())
            atomic_torch_save(output/'frozen_reward.pt', {'state_dict': reward.state_dict(),
                                                        'signature': signature})
        model.set_logger(configure(str(output / "sb3"), ["csv"]))
        callback_type = ResearchCallback
        if cfg.rl.get('diagnostics', {}).get('update_aligned', False):
            from .update_diagnostic import UpdateDiagnosticCallback
            callback_type = UpdateDiagnosticCallback
        if cfg.rl.get('critic_warmup') is not None:
            if cfg.algo != 'ppo' or not cfg.rl.diagnostics.get('update_aligned', False):
                raise ValueError('Critic warm-start experiments require update-aligned PPO.')
            from .recovery import recovery_callback
            callback_type = recovery_callback()
        callback = callback_type(cfg, output, reward, signature, demos)
        start = model.num_timesteps
        model.learn(total_timesteps=int(cfg.rl.steps) - start, callback=callback,
                    reset_num_timesteps=not bool(cfg.rl.resume))
        final_result = callback.evaluate()
        save_bundle(model, output / "last", signature, reward)
        final_digest = module_digest(model.policy)
        checks = {"reward_frozen": module_digest(reward) == signature["reward_digest"],
                  "reward_digest_before": signature["reward_digest"], "reward_digest_after": module_digest(reward),
                  "policy_changed": final_digest != initial_policy_digest,
                  "policy_final_digest": final_digest, "actual_total_timesteps": int(model.num_timesteps),
                  "updates": int(model._n_updates), "true_return_mean": final_result["true_return_mean"]}
        write_json(output / "verification.json", checks)
        write_json(output / "evaluation.json", final_result)
        if callback.stop_reason:
            manifest.update(status='stopped', stop_reason=callback.stop_reason)
            stop_name = 'screening.json' if callback.screen_history else 'stop.json'
            write_json(output/stop_name, {'stop_reason': callback.stop_reason,
                                         'history': callback.screen_history})
            from datetime import datetime, timezone
            manifest.update(completed_utc=datetime.now(timezone.utc).isoformat(), **checks)
            write_json(output/'manifest.json', manifest)
        else:
            finish_run(output, manifest, **checks)
        return output
    except BaseException as exc:
        if output is not None:
            manifest.update(status="failed", error=str(exc))
            write_json(output / "manifest.json", manifest)
        raise
    finally:
        env.close()
