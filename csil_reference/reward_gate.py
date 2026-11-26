"""Pre-RL acceptance gate: does the frozen BC-source reward rank truly better behaviour higher?

For each declared BC source, the gate scores behaviour with the RL discount, from t=0, and for every
(held-out expert, BC rollout) pair in which the true return says the expert is better, checks that the
learned discounted return agrees. Both sides of a gating comparison use the same action convention:

- ``state``: expert states scored with the BC mode action vs the BC deterministic rollout (also mode
  actions). It asks whether the reward prefers where the expert goes, which is what RL can exploit.
- ``stochastic``: the expert's own recorded actions vs BC rollouts with sampled actions.

``action_bias_reference`` (recorded expert actions vs the BC mode, the v1 "deterministic" check) is
reported only. A density reward gives its own mode a per-step bonus over any noisy action at the same
state, and the Minari SAC demonstrations are sampled with substantial noise, so that comparison
penalises the expert's noise rather than its behaviour.

A reward that fails a matched comparison gives a frozen-reward RL arm nothing to improve on, so those
arms are blocked; the refined arm, whose job is to correct the reward online, stays allowed.
Environment rewards only label pairs here. They never select a checkpoint and never enter RL. This
module is deliberately outside ``experiment.SOURCES`` so adding it leaves study signatures unchanged.
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from csil_reference import experiment as engine
from csil_reference import suite
from dataset.bc_dataset import file_digest, load_bc_dataset
from scripts import csil_experiment as shared
from wrappers.fixed_bc_wrapper import environment_spec, make_bc_env

FORMAT = 'copt-csil-reference-reward-gate-v2'
MODES = ('deterministic', 'stochastic')
RULE = ('For every (held-out expert, BC rollout) pair whose true return favours the expert, the learned '
        'discounted return from t=0 must also favour it, with matched action conventions: expert states '
        'with BC mode actions vs deterministic BC rollouts (state), and recorded expert actions vs '
        'sampled BC rollouts (stochastic). A source passes when both have at least min_pairs pairs and '
        'agreement >= min_agreement. Recorded expert actions vs the BC mode is reported, not gated.')


@dataclass(frozen=True)
class GateSettings:
    episodes: int = 10
    seed: int = 10000  # equals eval.seed, so deterministic rollouts reproduce the BC evaluation
    min_agreement: float = .7
    min_pairs: int = 10
    tail: int = 50

    def __post_init__(self):
        if self.episodes < 1 or self.min_pairs < 1 or self.tail < 1:
            raise ValueError('Gate episodes, min_pairs and tail must be positive')
        if not 0. < self.min_agreement <= 1.:
            raise ValueError('min_agreement must lie in (0, 1]')


def episode_record(learned, true_return, terminated, gamma, tail):
    learned = np.asarray(learned, dtype=np.float64)
    if not np.isfinite(learned).all() or not np.isfinite(true_return):
        raise FloatingPointError('Nonfinite reward while scoring a gate episode')
    discounted = float(np.sum(learned * gamma ** np.arange(len(learned))))
    tail_mean = float(learned[-tail:].mean()) if terminated and len(learned) > tail else None
    return dict(length=len(learned), terminated=bool(terminated), true_return=float(true_return),
                learned_return=discounted, learned_sum=float(learned.sum()), learned_tail_mean=tail_mean)


def agreement(experts, behaviours):
    wins, pairs = 0., 0
    for expert in experts:
        for behaviour in behaviours:
            if expert['true_return'] > behaviour['true_return']:
                pairs += 1
                difference = expert['learned_return'] - behaviour['learned_return']
                wins += 1. if difference > 0 else .5 if difference == 0 else 0.
    return dict(pairs=pairs, agreement=wins / pairs if pairs else None)


def compare(experts, experts_bc_mode, deterministic, stochastic):
    return dict(comparisons=dict(state=agreement(experts_bc_mode, deterministic),
                                 stochastic=agreement(experts, stochastic)),
                diagnostics=dict(action_bias_reference=agreement(experts, deterministic)))


def decide(comparisons, settings):
    enough = {mode: c['pairs'] >= settings.min_pairs for mode, c in comparisons.items()}
    if any(enough[mode] and c['agreement'] < settings.min_agreement for mode, c in comparisons.items()):
        return 'failed'
    return 'passed' if all(enough.values()) else 'inconclusive'


def allowed_cases(report, requested):
    if report['passed']:
        return list(requested)
    return [case for case in requested if suite.RL_CASES[case]['rl.refine_reward']]


def holdout_labels(path):
    with np.load(path, allow_pickle=False) as archive:
        if 'rewards' not in archive:
            raise ValueError('The gate holdout needs true per-step rewards to label pairs')
        ids, rewards = archive['episode_id'], archive['rewards'].reshape(-1).astype(np.float64)
        terminated = archive['terminated'].reshape(-1).astype(bool)
    if rewards.shape != ids.shape or not np.isfinite(rewards).all():
        raise ValueError('Holdout rewards must be finite and aligned with transitions')
    return ids, rewards, terminated


def declared_holdout(checkpoint, holdout):
    protocol_path = Path(checkpoint).parent / 'protocol.json'
    declared = json.loads(protocol_path.read_text())['protocol'].get('holdout') if protocol_path.is_file() else None
    if declared is None or declared['sha256'] != file_digest(holdout):
        raise ValueError('The gate must use the declared holdout of the BC source protocol')
    return declared


@torch.no_grad()
def score_holdout(actor, reward, holdout, labels, state, settings, gamma, allow_smoke):
    """Each held-out episode scored twice: recorded expert actions, and BC mode actions at its states."""
    ids, rewards, terminated = labels
    dataset, provenance = load_bc_dataset(holdout, state['spec'], len(np.unique(ids)), 0, allow_smoke)
    training = state['pretraining']['provenance']
    if set(provenance['episode_ids']) & set(training['episode_ids']):
        raise ValueError('The gate holdout overlaps the BC training episodes')
    if provenance['quality'] != training['quality']:
        raise ValueError('Gate holdout and BC training data carry different quality labels')
    obs, actions = dataset.tensors
    recorded, bc_mode, start = [], [], 0
    for episode in provenance['episode_ids']:
        index = np.flatnonzero(ids == episode)
        stop = start + len(index)
        states = obs[start:stop]
        labels_kw = dict(true_return=rewards[index].sum(), terminated=terminated[index[-1]],
                         gamma=gamma, tail=settings.tail)
        for rows, chosen in ((recorded, actions[start:stop]), (bc_mode, actor.deterministic(states))):
            learned = reward(states, chosen).squeeze(-1).numpy()
            rows.append(dict(episode_id=int(episode), **episode_record(learned, **labels_kw)))
        start = stop
    info = dict(path=provenance['path'], sha256=provenance['sha256'], episodes=len(recorded))
    return recorded, bc_mode, info


@torch.no_grad()
def rollouts(cfg, actor, reward, settings, stochastic, gamma):
    """Mirrors experiment.evaluate: same reset seeds and per-step noise stream."""
    env = make_bc_env(cfg)
    generator = torch.Generator().manual_seed(settings.seed + 2027)
    rows = []
    try:
        for episode in range(settings.episodes):
            obs, _ = env.reset(seed=settings.seed + episode)
            learned, true_return = [], 0.
            while True:
                x = torch.as_tensor(obs, dtype=torch.float32)[None]
                if stochastic:
                    noise = torch.randn((1, actor.settings.action_dim), generator=generator)
                    action = actor.sample(x, noise)[0]
                else:
                    action = actor.deterministic(x)
                learned.append(float(reward(x, action)))
                obs, true, terminated, truncated, _ = env.step(action[0].numpy())
                true_return += float(true)
                if terminated or truncated:
                    break
            rows.append(dict(reset_seed=settings.seed + episode,
                             **episode_record(learned, true_return, terminated, gamma, settings.tail)))
    finally:
        env.close()
    return rows


def gate_source(checkpoint, holdout, settings, allow_smoke=False):
    state, actor, reward = engine.load_checkpoint(checkpoint, 'cpu')
    if state['training_stage'] != 'bc':
        raise ValueError('The gate certifies BC source rewards only')
    cfg = OmegaConf.create(state['config'])
    env = make_bc_env(cfg)
    try:
        if environment_spec(cfg, env) != state['spec']:
            raise ValueError('Gate environment differs from the BC checkpoint')
    finally:
        env.close()
    labels = holdout_labels(holdout)
    declared_holdout(checkpoint, holdout)
    gamma = float(cfg.gamma)
    experts, experts_bc_mode, holdout_info = score_holdout(actor, reward, holdout, labels, state,
                                                           settings, gamma, allow_smoke)
    behaviours = {mode: rollouts(cfg, actor, reward, settings, mode == 'stochastic', gamma) for mode in MODES}
    result = compare(experts, experts_bc_mode, behaviours['deterministic'], behaviours['stochastic'])
    return dict(checkpoint=str(Path(checkpoint).resolve()), checkpoint_sha256=file_digest(checkpoint),
                bc_updates=state['pretraining']['updates'], gamma=gamma, holdout=holdout_info,
                status=decide(result['comparisons'], settings), **result,
                experts=experts, experts_bc_mode=experts_bc_mode, behaviours=behaviours)


def run_gate(output, demo_counts, seeds, source_case, checkpoint_update, holdout, settings, allow_smoke=False):
    sources = []
    for demos in demo_counts:
        for seed in seeds:
            checkpoint = suite.path(output, 'bc', demos, source_case, seed) / f'bc_u{checkpoint_update}.pt'
            sources.append(dict(demos=demos, seed=seed, **gate_source(checkpoint, holdout, settings, allow_smoke)))
    report = dict(format=FORMAT, rule=RULE, settings=asdict(settings), source_case=source_case,
                  source_updates=int(checkpoint_update), passed=all(s['status'] == 'passed' for s in sources),
                  statuses={f"d{s['demos']}/s{s['seed']}": s['status'] for s in sources}, sources=sources)
    directory = Path(output) / 'gate'
    directory.mkdir(parents=True, exist_ok=True)
    shared.json_write(directory / 'reward_gate.json', report)
    return report
