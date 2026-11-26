"""Pure trajectory statistics; no environment, policy or checkpoint dependency."""
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata


def spearman(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def pair_metrics(true, predicted, clusters, strata, min_gap=0., max_gap=None,
                 bootstrap=200, seed=0, tie_tolerance=1e-8):
    """Unordered pairs, true ties excluded, prediction ties receive half credit.

    Cluster bootstrap resamples whole reset-seed groups (or expert episodes).
    Shared trajectories do not become independent observations just because
    they occur in many pairs. Within-cluster pairs use one cluster weight.
    """
    true, predicted = np.asarray(true, float), np.asarray(predicted, float)
    n = len(true)
    if not (len(predicted) == len(clusters) == len(strata) == n):
        raise ValueError('Metric inputs must have equal lengths')
    if not np.isfinite(true).all() or not np.isfinite(predicted).all():
        raise ValueError('Nonfinite trajectory scores')
    if min_gap < 0 or (max_gap is not None and max_gap <= min_gap) or bootstrap < 0:
        raise ValueError('Invalid metric settings')
    i, j = np.triu_indices(n, 1)
    delta = true[i] - true[j]
    valid = np.abs(delta) > min_gap
    if max_gap is not None:
        valid &= np.abs(delta) <= max_gap
    i, j, delta = i[valid], j[valid], delta[valid]
    difference = predicted[i] - predicted[j]
    ties = np.abs(difference) <= tie_tolerance
    credit = np.where(ties, .5, (difference * delta > 0).astype(float))
    groups = defaultdict(list)
    for k, (a, b) in enumerate(zip(i, j)):
        groups[' | '.join(sorted((strata[a], strata[b])))].append(k)
    grouped = {name: dict(pairs=len(idx), agreement=float(credit[idx].mean())) for name, idx in sorted(groups.items())}
    result = dict(trajectories=n, clusters=len(set(clusters)), pairs=len(i),
                  agreement=float(credit.mean()) if len(i) else None,
                  predicted_ties=int(ties.sum()), spearman=spearman(true, predicted),
                  macro_agreement=float(np.mean([g['agreement'] for g in grouped.values()])) if grouped else None,
                  strata=grouped, ci95=None, bootstrap_valid=0)
    if not len(i) or len(set(clusters)) < 2:
        return result
    _, codes = np.unique(clusters, return_inverse=True)
    count = len(set(clusters))
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(bootstrap):
        weights = rng.multinomial(count, np.full(count, 1. / count))
        pair_weight = np.where(codes[i] == codes[j], weights[codes[i]], weights[codes[i]] * weights[codes[j]])
        if pair_weight.sum():
            estimates.append(float(np.dot(pair_weight, credit) / pair_weight.sum()))
    if estimates:
        result.update(ci95=np.quantile(estimates, [.025, .975]).tolist(), bootstrap_valid=len(estimates))
    return result


def evaluate_rows(rows, min_gap, hard_gap, bootstrap=200, seed=0):
    result = {}
    for label in ('true_return', 'true_discounted'):
        for difficulty, upper in (('all', None), ('hard', hard_gap)):
            def measure(selected):
                return pair_metrics([r[label] for r in selected], [r['learned_discounted'] for r in selected],
                                    [r['cluster'] for r in selected], [r['family'] + '/' + r['mode'] for r in selected],
                                    min_gap, upper, bootstrap, seed)
            result[label + '/' + difficulty] = measure(rows)
            if difficulty == 'all':
                for field in ('health', 'family', 'mode'):
                    result[label + '/by_' + field] = {
                        value: measure([r for r in rows if r[field] == value]) for value in sorted({r[field] for r in rows})}
    return result
