"""Local paired C3 BC pilot with original versus complete expert demonstrations.

Uses the existing training/evaluation engine without editing fingerprinted sources.
The terminal BC budget is fixed before training; evaluation never selects a model.
"""
import argparse
import csv
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
import torch

from csil_reference import experiment as engine
from csil_reference import suite
from csil_reference.reward_gate import GateSettings, gate_source
from dataset.bc_dataset import file_digest, load_bc_dataset
from scripts import csil_experiment as shared

ORIGINAL = ROOT / 'experts/bc_demo_count_20261028/Hopper-v5_train5.npz'
HOLDOUT = ROOT / 'experts/bc_demo_count_20261028/Hopper-v5_holdout10.npz'
GOOD_SINGLE = ROOT / 'experts/Hopper-v5.npz'
RAW = ROOT / 'experts/minari_cache/mujoco/hopper/expert-v0/data/main_data.hdf5'
SELECTION_SEED = 20261104


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dataset_info(path):
    with np.load(path, allow_pickle=False) as z:
        ids = z['episode_id']
        metadata = json.loads(str(z['metadata_json'].item()))
        episodes = []
        for episode in np.unique(ids):
            idx = np.flatnonzero(ids == episode)
            episodes.append(dict(episode_id=int(episode), length=len(idx),
                true_return=float(z['rewards'][idx].sum()),
                terminated=bool(z['terminated'][idx[-1]].item()),
                truncated=bool(z['truncated'][idx[-1]].item())))
    return dict(path=str(path.resolve()), sha256=file_digest(path),
                metadata=metadata, episodes=episodes)


def prepare_data(output):
    output.mkdir(parents=True, exist_ok=True)
    data_dir = output / 'data'
    data_dir.mkdir(exist_ok=True)
    original, holdout, single = map(dataset_info, (ORIGINAL, HOLDOUT, GOOD_SINGLE))
    old_ids = {e['episode_id'] for e in original['episodes']}
    holdout_ids = {e['episode_id'] for e in holdout['episodes']}
    kept = sorted(e['episode_id'] for e in original['episodes']
                  if e['length'] == 1000 and not e['terminated'] and e['truncated'])
    assert len(kept) == 3 and len(old_ids) == 5
    assert [e['episode_id'] for e in single['episodes']] == [987]
    assert 987 in kept and not old_ids & holdout_ids
    with h5py.File(RAW, 'r') as source:
        eligible = sorted(int(source[k].attrs['id']) for k in source
            if int(source[k].attrs['total_steps']) == 1000
            and not bool(source[k]['terminations'][-1])
            and bool(source[k]['truncations'][-1]))
        candidates = [ep for ep in eligible if ep not in old_ids | holdout_ids]
        replacement = np.random.default_rng(SELECTION_SEED).permutation(candidates)[:2].tolist()
        selected = kept + replacement
        target = data_dir / 'Hopper-v5_clean5.npz'
        if not target.exists():
            arrays = {k: [] for k in ('obs', 'actions', 'next_obs', 'terminated',
                                      'truncated', 'episode_id', 'rewards')}
            for episode in selected:
                ep = source[f'episode_{episode}']
                obs, actions = ep['observations'][:], ep['actions'][:]
                n = len(actions)
                assert n == 1000 and len(obs) == n + 1
                values = dict(obs=obs[:-1], actions=actions, next_obs=obs[1:],
                    terminated=ep['terminations'][:].reshape(-1, 1),
                    truncated=ep['truncations'][:].reshape(-1, 1),
                    episode_id=np.full(n, episode, dtype=np.int64),
                    rewards=ep['rewards'][:].reshape(-1, 1))
                for key, value in values.items():
                    arrays[key].append(value)
            metadata = dict(original['metadata'])
            for key in ('selected_arrays_sha256', 'selected_episode_indices',
                        'selected_episode_ids', 'selected_episode_returns'):
                metadata.pop(key, None)
            metadata.update(selection_seed=SELECTION_SEED, selected_episode_ids=selected,
                selection_rule='Keep the three complete original episodes; replace the two '
                'terminated episodes by seeded uniform draws from complete nonterminal '
                '1000-step episodes, excluding original training and holdout IDs. No return filtering.',
                raw_source=str(RAW.resolve()), raw_source_sha256=file_digest(RAW))
            with target.open('xb') as stream:
                np.savez_compressed(stream, **{k: np.concatenate(v) for k, v in arrays.items()},
                                    metadata_json=json.dumps(metadata))
    clean = dataset_info(target)
    assert {e['episode_id'] for e in clean['episodes']} == set(selected)
    assert not set(selected) & holdout_ids
    assert all(e['length'] == 1000 and not e['terminated'] and e['truncated']
               for e in clean['episodes'] + single['episodes'])
    spec = {k: original['metadata'][k] for k in ('env_id', 'env_kwargs',
              'max_episode_steps', 'obs_dim', 'action_low', 'action_high')}
    paths = {'original_d1': ORIGINAL, 'clean_d1': GOOD_SINGLE,
             'original_d5': ORIGINAL, 'clean_d5': target}
    selected_by_arm = {}
    for arm, path in paths.items():
        count = int(arm[-1])
        _, provenance = load_bc_dataset(path, spec, count=count, seed=0)
        selected_by_arm[arm] = provenance
    assert selected_by_arm['original_d1']['episode_ids'] == [593]
    assert selected_by_arm['clean_d1']['episode_ids'] == [987]
    receipt = dict(original=original, clean=clean, single=single, holdout=holdout,
        selection_seed=SELECTION_SEED, complete_pool_size=len(eligible), kept=kept,
        replacements=replacement, selected_by_arm=selected_by_arm,
        limitations=['Clean data contain more transitions at the same demonstration count.',
            'This is a selected-data pilot; it does not measure random-demo average performance.',
            'The existing holdout is a reused development set, not an untouched test set.'])
    shared.json_write(output / 'data_manifest.json', receipt)
    return paths, receipt


def configuration(path, demos, seed, updates, snapshots, episodes, threads):
    cfg = engine.configuration([f'bc.updates={updates}',
        f'bc.snapshots={json.dumps(snapshots)}', f'rl.checkpoint_update={updates}',
        f'eval.episodes={episodes}', 'bc.log_every=400', 'bc.checkpoint_every=400'])
    cfg.expert.path, cfg.holdout = str(path.resolve()), str(HOLDOUT.resolve())
    cfg.expert.demos, cfg.expert.seed, cfg.seed = demos, 0, seed
    cfg.device, cfg.torch_threads = 'cpu', threads
    return cfg


def metrics(evaluation):
    episodes = evaluation['episodes']
    return dict(mean_return=evaluation['mean_return'], mean_length=evaluation['mean_length'],
        episode_std=float(np.std([e['true_return'] for e in episodes], ddof=1)) if len(episodes) > 1 else 0.,
        full_fraction=float(np.mean([e['length'] == 1000 and not e['terminated'] for e in episodes])),
        terminated_fraction=float(np.mean([e['terminated'] for e in episodes])))


def summarize(output, args):
    rows = []
    for path in sorted((output / 'jobs').glob('*/s*/summary.json')):
        arm, seed = path.parent.parent.name, int(path.parent.name[1:])
        for row in read_json(path)['rows']:
            item = dict(arm=arm, demos=int(arm[-1]), seed=seed, updates=row['updates'],
                        train_rmse=row['train']['rmse'], holdout_rmse=row['holdout']['rmse'])
            for mode in ('deterministic', 'stochastic'):
                item.update({f'{mode}_{k}': v for k, v in metrics(row[mode]).items()})
            rows.append(item)
    fields = list(rows[0]) if rows else []
    if rows:
        with (output / 'comparison.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)
    final = [r for r in rows if r['updates'] == args.updates]
    paired = []
    for demos in (1, 5):
        for seed in args.seeds:
            original = next((r for r in final if r['arm'] == f'original_d{demos}' and r['seed'] == seed), None)
            clean = next((r for r in final if r['arm'] == f'clean_d{demos}' and r['seed'] == seed), None)
            if original and clean:
                paired.append(dict(demos=demos, seed=seed,
                    deterministic_delta=clean['deterministic_mean_return']-original['deterministic_mean_return'],
                    stochastic_delta=clean['stochastic_mean_return']-original['stochastic_mean_return']))
    gates = {}
    for path in sorted((output / 'jobs').glob('*/s*/gate.json')):
        info = read_json(path)
        gates[f'{path.parent.parent.name}/{path.parent.name}'] = dict(
            status=info['status'], comparisons=info['comparisons'])
    result = dict(terminal_budget=args.updates, paired_deltas=paired, terminal_rows=final,
                  gates=gates, completed_bc_jobs=len(final), expected_bc_jobs=4*len(args.seeds))
    shared.json_write(output / 'results.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/csil_clean_demo_probe_20261104')
    parser.add_argument('--phase', choices=['prepare', 'smoke', 'run', 'report'], default='run')
    parser.add_argument('--updates', type=int, default=4000)
    parser.add_argument('--snapshots', type=int, nargs='+', default=[400, 1600, 4000])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.phase == 'report':
        print(json.dumps(summarize(output, args), indent=2)); return
    if max(args.snapshots) != args.updates or min(args.snapshots) < 1:
        parser.error('Snapshots must end at the fixed terminal budget')
    torch.set_num_threads(args.threads)
    before = {p: file_digest(ROOT / p) for p in engine.SOURCES}
    protected = {str(p): file_digest(p) for p in (ORIGINAL, HOLDOUT, GOOD_SINGLE, RAW)}
    paths, receipt = prepare_data(output)
    if args.phase == 'prepare':
        print(json.dumps(receipt['selected_by_arm'], indent=2)); return
    if args.phase == 'smoke':
        cfg = configuration(paths['clean_d5'], 5, 0, 16, [16], 2, args.threads)
        directory = output / 'smoke'
        prepared = engine.prepare(cfg)
        engine.train_bc(prepared, directory, resume=(directory / 'last.pt').exists())
        gate = gate_source(directory / 'bc_u16.pt', HOLDOUT, GateSettings(episodes=2, min_pairs=1))
        shared.json_write(directory / 'gate.json', gate)
        assert len(gate['experts']) == 10 and len(gate['behaviours']['deterministic']) == 2
        assert before == {p: file_digest(ROOT / p) for p in engine.SOURCES}
        print(json.dumps(dict(smoke='passed', fingerprinted_sources_unchanged=True))); return
    contract = dict(updates=args.updates, snapshots=args.snapshots, seeds=args.seeds,
        episodes=args.episodes, threads=args.threads, device='cpu', case='C3',
        eval_seed=10000, source_hashes=before, protected_inputs=protected,
        data={arm: file_digest(path) for arm, path in paths.items()},
        python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
        platform=platform.platform(), runner_sha256=file_digest(Path(__file__)),
        interpretation='Fixed-budget paired BC/data-quality pilot; no RL convergence claim.')
    manifest_path = output / 'experiment.json'
    if manifest_path.exists() and read_json(manifest_path)['contract'] != contract:
        raise ValueError('Pilot contract changed; use another output directory')
    if not manifest_path.exists():
        shared.json_write(manifest_path, dict(contract=contract, started_unix=time.time(),
            command=[sys.executable, *sys.argv], status='running'))
    for seed in args.seeds:
        for demos in (1, 5):
            for kind in ('original', 'clean'):
                arm = f'{kind}_d{demos}'
                directory = output / 'jobs' / arm / f's{seed}'
                cfg = configuration(paths[arm], demos, seed, args.updates,
                                    args.snapshots, args.episodes, args.threads)
                prepared = engine.prepare(cfg)
                if not suite.complete(directory, prepared[-1]['signature']):
                    start = time.time()
                    print(json.dumps(dict(stage='job_start', arm=arm, seed=seed)), flush=True)
                    engine.train_bc(prepared, directory, resume=(directory / 'last.pt').exists())
                    suite.mark_complete(directory, prepared[-1]['signature'])
                    print(json.dumps(dict(stage='job_complete', arm=arm, seed=seed,
                                          seconds=time.time()-start)), flush=True)
                checkpoint = directory / f'bc_u{args.updates}.pt'
                gate_path = directory / 'gate.json'
                if not gate_path.exists():
                    gate = gate_source(checkpoint, HOLDOUT, GateSettings(episodes=args.episodes))
                    shared.json_write(gate_path, gate)
                result = summarize(output, args)
                print(json.dumps(dict(stage='pilot_progress', completed=result['completed_bc_jobs'],
                                      expected=result['expected_bc_jobs'])), flush=True)
    assert before == {p: file_digest(ROOT / p) for p in engine.SOURCES}
    assert protected == {str(p): file_digest(p) for p in (ORIGINAL, HOLDOUT, GOOD_SINGLE, RAW)}
    manifest = read_json(manifest_path)
    manifest.update(status='complete', finished_unix=time.time(),
        fingerprinted_sources_unchanged=True, protected_inputs_unchanged=True,
        completed_bc_jobs=result['completed_bc_jobs'])
    assert result['completed_bc_jobs'] == result['expected_bc_jobs']
    shared.json_write(manifest_path, manifest)
    print(json.dumps(dict(stage='pilot_complete', results=str(output / 'results.json'))), flush=True)


if __name__ == '__main__':
    main()
