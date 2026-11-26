import numpy as np
import torch

from .envs import make_env
from .networks import physical_action
from .runtime import preserve_rng


def actor_predictor(actor, transform, spec, kind):
    device = next(actor.parameters()).device

    @torch.no_grad()
    def predict(obs):
        state = transform(torch.as_tensor(obs, device=device, dtype=torch.float32)[None])
        # SquashedActor exposes an explicit deterministic mode.  Legacy BC
        # checkpoints use ActorStd/ShapedStdDiscriminator and expose their
        # deterministic action as the distribution mean instead.
        if hasattr(actor, "deterministic"):
            action = actor.deterministic(state)
        else:
            distribution = actor(state)
            if not hasattr(distribution, "mean"):
                raise TypeError("Actor must provide deterministic() or a distribution mean.")
            action = distribution.mean
        return physical_action(action.cpu().numpy()[0], spec)
    return predict


def support_distances(observations, actions, demos, max_points=4096):
    """Descriptive nearest-demo distance, not a proof of OOD generalization."""
    states = demos.arrays["obs"]
    obs_mean, obs_std = states.mean(0), states.std(0).clip(1e-3)
    low = np.array(demos.metadata["action_low"])
    span = np.array(demos.metadata["action_high"]) - low
    reference = np.concatenate([(states - obs_mean) / obs_std,
                                2 * (demos.arrays["actions"] - low) / span - 1], axis=1)
    queries = np.concatenate([(observations - obs_mean) / obs_std,
                              2 * (actions - low) / span - 1], axis=1)
    if len(reference) > max_points:
        index = np.random.default_rng(0).choice(len(reference), max_points, replace=False)
        reference = reference[index]
    ref = torch.as_tensor(reference, dtype=torch.float32)
    distances = []
    for chunk in np.array_split(queries, max(1, (len(queries) + 127) // 128)):
        distances.extend(torch.cdist(torch.as_tensor(chunk, dtype=torch.float32), ref).min(1).values.tolist())
    return {"demo_nn_distance_mean": float(np.mean(distances)),
            "demo_nn_distance_p95": float(np.percentile(distances, 95)),
            "demo_nn_reference_points": len(reference), "demo_nn_query_points": len(queries)}


def evaluate_policy(cfg, predict, reward_model=None, demos=None):
    if cfg.eval.episodes < 1:
        raise ValueError("eval.episodes must be positive.")
    returns, learned_returns, lengths = [], [], []
    detailed = reward_model is not None and hasattr(reward_model, 'diagnostics')
    diagnostic_sums, diagnostic_count = {}, 0
    discounted_returns, terminal_flags, displacements = [], [], []
    diagnostic_rewards = []
    support_obs, support_actions = [], []
    # Reservoir sampling gives diagnostics across all evaluated episodes.
    reservoir = np.random.default_rng(42)
    seen = 0
    reward_rng = None
    if reward_model is not None and hasattr(reward_model, "generator"):
        reward_rng = reward_model.generator.get_state()
    env = make_env(cfg)
    try:
        with preserve_rng():
            for episode in range(int(cfg.eval.episodes)):
                obs, _ = env.reset(seed=int(cfg.eval.seed) + episode)
                ret, learned, length = 0.0, 0.0, 0
                discounted = 0.0
                start_x = float(env.unwrapped.data.qpos[0]) if detailed and hasattr(env.unwrapped, 'data') else None
                while True:
                    action = np.clip(predict(obs), env.action_space.low, env.action_space.high)
                    next_obs, reward, terminated, truncated, _ = env.step(action)
                    if demos is not None:
                        seen += 1
                        idx = seen - 1 if seen <= cfg.eval.support_max_queries else reservoir.integers(seen)
                        if idx < cfg.eval.support_max_queries:
                            if idx == len(support_obs):
                                support_obs.append(obs.copy())
                                support_actions.append(action.copy())
                            else:
                                support_obs[idx], support_actions[idx] = obs.copy(), action.copy()
                    ret += float(reward)
                    if reward_model is not None:
                        if detailed:
                            values = reward_model.diagnostics(obs[None], action[None])
                            step_reward = (values['training_reward'].item() if 'training_reward' in values
                                           else values['relative_reward_unscaled'].item()*reward_model.scale)
                            for key, value in values.items():
                                diagnostic_sums[key] = diagnostic_sums.get(key, 0.) + value.item()
                            diagnostic_sums['support_zero_fraction'] = diagnostic_sums.get('support_zero_fraction', 0.) + float(values['support_weight'].item() == 0.)
                            diagnostic_count += 1
                            diagnostic_rewards.append(step_reward)
                        else:
                            step_reward = reward_model.reward(obs[None], action[None], next_obs[None],
                                                             [[terminated]], [[reward]]).item()
                        learned += step_reward
                        discounted += float(cfg.gamma)**length * step_reward
                    length += 1
                    obs = next_obs
                    if terminated or truncated:
                        break
                returns.append(ret)
                learned_returns.append(learned)
                lengths.append(length)
                discounted_returns.append(discounted)
                terminal_flags.append(bool(terminated))
                if start_x is not None:
                    displacements.append(float(env.unwrapped.data.qpos[0])-start_x)
    finally:
        env.close()
        if reward_rng is not None:
            reward_model.generator.set_state(reward_rng)
    result = {"true_returns": returns, "true_return_mean": float(np.mean(returns)),
              "true_return_std": float(np.std(returns)), "episode_lengths": lengths,
              "evaluation_seeds": [int(cfg.eval.seed) + i for i in range(int(cfg.eval.episodes))]}
    if reward_model is not None:
        result["learned_returns"] = learned_returns
        result["learned_return_mean"] = float(np.mean(learned_returns))
    if detailed:
        result.update(discounted_learned_return_mean=float(np.mean(discounted_returns)),
                      terminated_fraction=float(np.mean(terminal_flags)),
                      **{f'{key}_mean' if not key.endswith('fraction') else key: val/diagnostic_count
                         for key, val in diagnostic_sums.items()})
        sample = np.asarray(diagnostic_rewards)
        result.update(positive_reward_fraction=float((sample>0).mean()),
                      negative_reward_fraction=float((sample<0).mean()),
                      reward_p05=float(np.quantile(sample,.05)),
                      reward_p50=float(np.quantile(sample,.5)),
                      reward_p95=float(np.quantile(sample,.95)))
        if displacements:
            result['forward_displacement_mean'] = float(np.mean(displacements))
    if demos is not None and support_obs:
        result.update(support_distances(np.array(support_obs), np.array(support_actions), demos,
                                        cfg.eval.support_max_points))
    return result
