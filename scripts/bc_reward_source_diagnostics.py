"""Source-aligned preference diagnostics; no model updates or score calibration."""
import copy

import h5py
import numpy as np


def read_replay(path):
    keys = ('observations', 'actions', 'rewards', 'terminals', 'timeouts', 'next_observations')
    if str(path).lower().endswith('.npz'):
        with np.load(path, allow_pickle=False) as f:
            data = {k: f[k] for k in keys if k in f}
    else:
        with h5py.File(path, 'r') as f:
            data = {k: f[k][()] for k in keys if k in f}
    required = ('observations', 'actions', 'rewards')
    if not all(k in data for k in required):
        raise ValueError('Preference source requires observations/actions/rewards')
    data['observations'] = np.asarray(data['observations'], dtype='float32')
    data['actions'] = np.asarray(data['actions'], dtype='float32')
    data['rewards'] = np.asarray(data['rewards'], dtype='float64').reshape(-1)
    n = len(data['rewards'])
    if (not n or data['observations'].ndim != 2 or data['actions'].ndim != 2
            or len(data['observations']) != n or len(data['actions']) != n
            or not all(np.isfinite(data[k]).all() for k in required)):
        raise ValueError('Invalid aligned preference source arrays')
    ends = np.zeros(n, dtype=bool)
    for name in ('terminals', 'timeouts'):
        flags = np.asarray(data.get(name, np.zeros(n))).reshape(-1)
        if len(flags) != n or not np.isin(flags, [0, 1]).all():
            raise ValueError('Invalid source episode boundaries')
        ends |= flags.astype(bool)
    if 'next_observations' in data:
        nxt = np.asarray(data['next_observations'])
        if nxt.shape != data['observations'].shape or not np.isfinite(nxt).all():
            raise ValueError('Invalid source next_observations')
        ends[:-1] |= ~np.isclose(nxt[:-1], data['observations'][1:], rtol=1e-5, atol=1e-5).all(axis=1)
    data['ends'] = ends
    data['episode_ids'] = np.cumsum(np.r_[0, ends[:-1]])
    return data


def match_preferences(data, records, replay, clip_action=.999, require_script_agreement=False):
    """Require unique, complete sequence matches under declared upstream clipping."""
    if not 0 < clip_action <= 1:
        raise ValueError('clip_action must lie in (0,1]')
    obs, actions, rewards = [replay[k] for k in ('observations', 'actions', 'rewards')]
    queries = {np.asarray(x[0], dtype='float32').tobytes(): []
               for side in (1, 2) for x in data[f'obs_{side}']}
    for start, row in enumerate(obs):
        key = row.tobytes()
        if key in queries:
            queries[key].append(start)
    original = dict(data)
    original_actions, true_rewards = {1: [], 2: []}, {1: [], 2: []}
    mappings, changed_coordinates, coordinates, changed_pairs = [], 0, 0, 0
    parent = {}

    def find(key):
        parent.setdefault(key, key)
        root = key
        while parent[root] != root:
            root = parent[root]
        while parent[key] != key:
            previous = parent[key]
            parent[key] = root
            key = previous
        return root

    for i in range(len(data['label'])):
        row = {'pair_id': i}
        for side in (1, 2):
            x, a = [np.asarray(data[f'{k}_{side}'][i], dtype='float32') for k in ('obs', 'action')]
            n = len(x)
            matches = [j for j in queries[x[0].tobytes()] if j+n <= len(obs)
                and np.array_equal(obs[j:j+n], x)
                and np.array_equal(np.clip(actions[j:j+n], -clip_action, clip_action), a)]
            if len(matches) != 1:
                raise ValueError(f'Pair {i} side {side}: expected one full source match, found {len(matches)}')
            start = matches[0]
            if replay['ends'][start:start+n-1].any():
                raise ValueError(f'Pair {i} side {side} crosses a source episode boundary')
            actual = actions[start:start+n].copy()
            true = rewards[start:start+n].copy()
            changed = int(np.count_nonzero(actual != a))
            changed_coordinates += changed
            coordinates += actual.size
            original_actions[side].append(actual)
            true_rewards[side].append(true)
            row.update({f'start_{side}': start, f'length_{side}': n,
                f'source_episode_{side}': int(replay['episode_ids'][start]),
                f'true_return_{side}': float(true.sum()), f'changed_coordinates_{side}': changed})
        row['true_return_gap'] = row['true_return_2']-row['true_return_1']
        row['absolute_return_gap'] = abs(row['true_return_gap'])
        row['action_clipped'] = bool(row['changed_coordinates_1'] or row['changed_coordinates_2'])
        changed_pairs += int(row['action_clipped'])
        parent[find(row['source_episode_2'])] = find(row['source_episode_1'])
        mappings.append(row)
    matched_records, components = copy.deepcopy(records), {}
    for row, record in zip(mappings, matched_records):
        root = find(row['source_episode_1'])
        components.setdefault(root, len(components))
        record['segment_component'] = record['component']
        record['component'] = components[root]
    for side in (1, 2):
        original[f'action_{side}'] = np.stack(original_actions[side])
    gap = np.asarray([r['true_return_gap'] for r in mappings])
    labels = np.asarray(data['label'])
    eligible = labels != .5
    agreement = float(np.mean((gap[eligible] > 0) == labels[eligible])) if eligible.any() else None
    if require_script_agreement and (not eligible.all() or np.any(gap == 0) or agreement != 1.):
        raise ValueError('Recovered source rewards do not reproduce all script preference labels')
    counts = np.bincount([r['component'] for r in matched_records])
    info = dict(matched_pairs=len(mappings), matched_segments=2*len(mappings), all_matches_unique=True,
        action_clip=clip_action, matching='exact complete float32 observations and clipped actions',
        pairs_with_clipped_actions=changed_pairs, changed_action_coordinate_fraction=changed_coordinates/coordinates,
        script_or_human_label_agreement=agreement, source_episodes=len(parent),
        trajectory_components=len(components), largest_component_pairs=int(counts.max()),
        bootstrap_unit='connected components sharing an original source trajectory',
        limitation='A single/giant trajectory component can make a useful bootstrap CI unavailable; public development pairs.')
    arrays = {f'{name}_{side}': value for side in (1, 2) for name, value in
              [('original_actions', original[f'action_{side}']), ('true_rewards', np.stack(true_rewards[side]))]}
    return original, matched_records, mappings, arrays, info


def gap_diagnostics(rows, summary, mappings, edges, metric_fn):
    """Attach source identities and errors; bins are fixed before model scoring."""
    gaps = np.asarray([r['absolute_return_gap'] for r in mappings])
    signed = np.asarray([r['true_return_gap'] for r in mappings])
    labels = np.asarray([r['label_segment2'] for r in rows])
    margins = np.asarray([r['margin_2_minus_1'] for r in rows])
    for row, source in zip(rows, mappings):
        row.update(source)
        correct = .5 if row['margin_2_minus_1'] == 0 else float((row['margin_2_minus_1'] > 0) == (row['label_segment2'] == 1))
        row['correctness'] = None if row['label_segment2'] == .5 else correct
    summary['gap_strata'] = []
    for left, right in zip([0.]+list(edges), list(edges)+[np.inf]):
        mask = (gaps >= left) & (gaps < right)
        summary['gap_strata'].append(dict(lower=left, upper=right if np.isfinite(right) else None,
            **metric_fn(labels[mask], margins[mask])))
    summary['clipping_strata'] = {}
    for altered in (False, True):
        mask = np.asarray([r['action_clipped'] == altered for r in mappings])
        summary['clipping_strata']['affected' if altered else 'unchanged'] = metric_fn(labels[mask], margins[mask])
    summary['source_reward_preference'] = metric_fn((signed > 0).astype(float), margins)
    wrong = [r for r in rows if r['correctness'] == 0]
    return sorted(wrong, key=lambda r: abs(r['margin_2_minus_1']), reverse=True)[:20]


def compare_action_variants(supplied, original, metric_fn, bootstrap=0, seed=0):
    rows = []
    for left, right in zip(supplied, original):
        if left['pair_id'] != right['pair_id'] or left['label_segment2'] != right['label_segment2']:
            raise ValueError('Action comparisons require aligned pairs and labels')
        rows.append(dict(pair_id=left['pair_id'], label_segment2=left['label_segment2'],
            true_return_gap=left['true_return_gap'], supplied_margin=left['margin_2_minus_1'],
            original_margin=right['margin_2_minus_1'], supplied_correctness=left['correctness'],
            original_correctness=right['correctness'],
            prediction_changed=bool(np.sign(left['margin_2_minus_1']) != np.sign(right['margin_2_minus_1'])),
            source_episode_1=left['source_episode_1'], source_episode_2=left['source_episode_2']))
    y = np.asarray([r['label_segment2'] for r in rows])
    a = metric_fn(y, np.asarray([r['supplied_margin'] for r in rows]))
    b = metric_fn(y, np.asarray([r['original_margin'] for r in rows]))
    summary = dict(pairs=len(rows), prediction_change_fraction=float(np.mean([r['prediction_changed'] for r in rows])),
        supplied_accuracy=a['accuracy'], original_accuracy=b['accuracy'],
        accuracy_change=None if a['accuracy'] is None else b['accuracy']-a['accuracy'], accuracy_change_ci95=None)
    groups = {}
    for i, row in enumerate(supplied):
        if row['correctness'] is not None:
            groups.setdefault(row.get('component', i), []).append(i)
    if bootstrap and len(groups) >= 2:
        blocks = list(groups.values())
        rng = np.random.default_rng(seed)
        values = []
        for _ in range(bootstrap):
            indices = [i for j in rng.integers(len(blocks), size=len(blocks)) for i in blocks[j]]
            values.append(np.mean([original[i]['correctness']-supplied[i]['correctness'] for i in indices]))
        summary['accuracy_change_ci95'] = np.quantile(values, [.025, .975]).tolist()
    return rows, summary
