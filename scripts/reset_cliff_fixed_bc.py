"""Two real BC epochs, exact recovered reward, and sampled hard Q-learning.

The generative training protocol samples a successor for every (h,s,a) per
sweep. Dynamic programming is a separate oracle, never the learned Q table.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def expected_next(values, rho):
    result = np.full((len(rho) + 1, 2), values[-1])
    result[:-1, 0] = rho @ values[:-1]
    return result


def pretrain_bc(horizon, rho, epochs=2, seed=0, lr=.5, q_min=0., q_max=2.):
    if horizon < 1 or len(rho) < 2 or epochs < 1 or not q_max > q_min:
        raise ValueError('Positive horizon/epochs, >=2 good states and ordered Q bounds required')
    rng = np.random.default_rng(seed)
    trajectory = rng.choice(len(rho), size=horizon, p=rho)
    q = np.full((horizon, len(rho) + 1, 2), q_min, dtype=np.float64)
    visited = np.zeros((horizon, len(rho)), dtype=bool)
    visited[np.arange(horizon), trajectory] = True
    trace = []
    for epoch in range(epochs):
        for h in rng.permutation(horizon):
            logits = q[h, trajectory[h]]
            probabilities = np.exp(logits - np.logaddexp.reduce(logits))
            # Projected gradient ascent on log pi_E. Unvisited entries stay tied.
            q[h, trajectory[h]] = np.clip(logits + lr * (np.array([1., 0.]) - probabilities), q_min, q_max)
        nll = np.mean(np.logaddexp.reduce(q[np.arange(horizon), trajectory], axis=-1)
                      - q[np.arange(horizon), trajectory, 0])
        trace.append({'epoch': epoch + 1, 'nll': float(nll)})
    return q, visited, trajectory, trace


def recover_and_solve(qhat, rho, gamma=1.):
    horizon, states, _ = qhat.shape
    vhat = np.zeros((horizon + 1, states))  # V_{H+1}=0, including bad state
    vhat[:-1] = np.logaddexp.reduce(qhat, axis=-1)
    reward = np.array([qhat[h] - gamma * expected_next(vhat[h + 1], rho) for h in range(horizon)])
    hard, soft = np.zeros_like(qhat), np.zeros_like(qhat)
    value, soft_value = np.zeros_like(vhat), np.zeros_like(vhat)
    for h in reversed(range(horizon)):
        hard[h] = reward[h] + gamma * expected_next(value[h + 1], rho)
        value[h] = hard[h].max(-1)
        soft[h] = reward[h] + gamma * expected_next(soft_value[h + 1], rho)
        soft_value[h] = np.logaddexp.reduce(soft[h], axis=-1)
    return {'qhat': qhat, 'vhat': vhat, 'reward': reward, 'hard_q': hard,
            'hard_v': value, 'soft_q': soft, 'delta': value - vhat}


def q_learning(reward, rho, sweeps=12000, seed=1, gamma=1.):
    """Generative tabular Q-learning; no expert labels in the TD update."""
    if sweeps < 1:
        raise ValueError('Q-learning requires a positive sweep count')
    rng = np.random.default_rng(seed)
    horizon, states, _ = reward.shape
    q = np.zeros_like(reward)
    for iteration in range(1, sweeps + 1):
        alpha = iteration ** -.7
        for h in reversed(range(horizon)):
            target = reward[h].copy()
            if h < horizon - 1:
                successors = np.full((states, 2), states - 1, dtype=int)
                successors[:-1, 0] = rng.choice(states - 1, size=states - 1, p=rho)
                target += gamma * q[h + 1].max(-1)[successors]
            q[h] += alpha * (target - q[h])
    return q


def tie_aware_probability(q, atol=1e-10):
    gap = q[..., 0] - q[..., 1]
    return np.where(gap > atol, 1., np.where(gap < -atol, 0., .5))


def true_return(probability, rho):
    survival, result = 1., 0.
    for stage in probability:
        survival *= rho @ stage
        result += survival
    return float(result)


def render(output, arrays, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'pdf.fonttype': 42})
    h, n = arrays['visited'].shape
    r = arrays['reward'][:, :n]
    panels = [r[:, :, 0], r[:, :, 1], arrays['delta'][:-1, :n] - arrays['delta'][:-1, -1, None],
              arrays['qhat'][:, :n, 0] - arrays['qhat'][:, :n, 1],
              arrays['hard_q'][:, :n, 0] - arrays['hard_q'][:, :n, 1],
              arrays['learned_q'][:, :n, 0] - arrays['learned_q'][:, :n, 1]]
    titles = ['Recovered reward: good action', 'Recovered reward: bad action',
              'Delta(good state) - Delta(bad state)', 'BC action gap',
              'Hard DP action gap (oracle)', 'Sampled Q-learning action gap']
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    for i, (ax, values, title) in enumerate(zip(axes.flat, panels, titles)):
        limit = max(abs(x).max() for x in (panels[:2] if i < 2 else panels[3:] if i >= 3 else [values]))
        im = ax.imshow(values, aspect='auto', cmap='RdBu',
                       norm=TwoSlopeNorm(vmin=-max(limit, 1e-9), vcenter=0, vmax=max(limit, 1e-9)))
        row, col = np.nonzero(arrays['visited'])
        ax.scatter(col, row, marker='s', s=42, facecolors='none', edgecolors='black', linewidths=1)
        ax.set(title=title, xlabel='Good state', ylabel='Time step',
               xticks=np.arange(n), yticks=np.arange(h), yticklabels=np.arange(1, h + 1))
        fig.colorbar(im, ax=ax, shrink=.8)
    fig.suptitle(f'Reset cliff: one demonstration, {report["protocol"]["bc_epochs"]} BC epochs\n'
                 'Outlined cells are observed; final-step unseen actions remain tied', fontsize=14)
    fig.savefig(output / 'reset_cliff.png', dpi=180)
    fig.savefig(output / 'reset_cliff.pdf')
    plt.close(fig)


def run(output, horizon=6, good_states=8, epochs=2, sweeps=12000, seed=0, plot=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'result.json').exists():
        raise FileExistsError(f'Use a new output directory: {output}')
    rho = np.full(good_states, 1 / good_states)
    qhat, visited, trajectory, training = pretrain_bc(horizon, rho, epochs, seed)
    result = recover_and_solve(qhat, rho)
    learned = q_learning(result['reward'], rho, sweeps, seed + 1)
    advantage = result['delta'][:-1, :-1] - result['delta'][:-1, -1, None]
    early_unseen = ~visited.copy()
    early_unseen[-1] = False
    exact_gap = result['hard_q'][:, :-1, 0] - result['hard_q'][:, :-1, 1]
    learned_gap = learned[:, :-1, 0] - learned[:, :-1, 1]
    reward_gap = result['reward'][:, :-1, 0] - result['reward'][:, :-1, 1]
    final_unseen = ~visited[-1]
    minimum = lambda values: float(values.min()) if values.size else None
    metrics = {
        'minimum_delta_good_minus_bad': float(advantage.min()),
        'expert_minimum_immediate_reward_gap': minimum(reward_gap[visited]),
        'unseen_nonfinal_minimum_immediate_reward_gap': minimum(reward_gap[early_unseen]),
        'unseen_nonfinal_minimum_exact_action_gap': minimum(exact_gap[early_unseen]),
        'unseen_nonfinal_minimum_learned_action_gap': minimum(learned_gap[early_unseen]),
        'unseen_final_action_gaps': learned_gap[-1, final_unseen].tolist(),
        'soft_recovery_max_error': float(np.abs(result['soft_q'] - qhat).max()),
        'learned_q_max_error_to_dp': float(np.abs(learned - result['hard_q']).max()),
        'bc_tie_aware_true_return': true_return(tie_aware_probability(qhat[:, :-1]), rho),
        'hard_dp_tie_aware_true_return': true_return(tie_aware_probability(result['hard_q'][:, :-1]), rho),
        'q_learning_tie_aware_true_return': true_return(tie_aware_probability(learned[:, :-1]), rho),
        'expert_true_return': float(horizon),
    }
    report = {'protocol': {'horizon': horizon, 'good_states': good_states, 'rho': rho.tolist(),
               'seed': seed, 'bc_epochs': epochs, 'bc_lr': .5, 'q_bounds': [0., 2.],
               'demo_trajectories': 1, 'trajectory': trajectory.tolist(), 'q_learning_sweeps': sweeps,
               'sampled_transitions': sweeps * horizon * (good_states + 1) * 2,
               'rl_sampling': 'generative; every time/state/action pair, sampled successor',
               'boundary': 'bad state is absorbing until H; V_(H+1)=0', 'ties': 'uniform'},
              'training': training, 'metrics': metrics,
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    report['checks'] = {'soft_recovers_qhat': metrics['soft_recovery_max_error'] < 1e-10,
        'delta_inequality': metrics['minimum_delta_good_minus_bad'] >= -1e-10,
        'expert_reward_gap_positive': bool(np.all(reward_gap[visited] > 0)),
        'unseen_nonfinal_hard_action_correct': bool(np.all(exact_gap[early_unseen] > 0)),
        'unseen_nonfinal_learned_action_correct': bool(np.all(learned_gap[early_unseen] > 0)),
        'unseen_final_ties_retained': bool(np.allclose(learned_gap[-1, final_unseen], 0))}
    arrays = dict(result, learned_q=learned, visited=visited, rho=rho)
    np.savez_compressed(output / 'tables.npz', **arrays)
    with (output / 'state_table.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['h', 'state', 'observed', 'reward_a1', 'reward_a2', 'delta_minus_bad',
                         'bc_action_gap', 'hard_action_gap', 'learned_action_gap'])
        for h in range(horizon):
            for s in range(good_states):
                writer.writerow([h + 1, s, int(visited[h, s]), *result['reward'][h, s], advantage[h, s],
                                 qhat[h, s, 0] - qhat[h, s, 1], exact_gap[h, s], learned_gap[h, s]])
    (output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if plot:
        render(output, arrays, report)
    if not all(report['checks'].values()):
        raise AssertionError(f'Experiment checks failed: {report["checks"]}')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--horizon', type=int, default=6)
    parser.add_argument('--good-states', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--sweeps', type=int, default=12000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.horizon, args.good_states, args.epochs, args.sweeps,
                         args.seed, not args.no_plot), indent=2))
