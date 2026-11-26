"""Configuration, provenance and read-only adapters to existing checkpoints."""
import hashlib
import json
import platform
import re
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from csil_reference import experiment as engine
from csil_reference.models import build_actor
from dataset.bc_dataset import file_digest
from reward_benchmark import FAMILY

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def new_directory(path):
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f'Refusing to overwrite existing artifacts: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path


def code_hashes():
    files = [ROOT / p for p in engine.SOURCES]
    files += sorted((ROOT / 'reward_benchmark').glob('*.py'))
    files += [ROOT / 'scripts/run_reward_benchmark.py']
    return {str(p.relative_to(ROOT)).replace('\\', '/'): file_digest(p) for p in files}


def runtime():
    import gymnasium
    import mujoco
    return dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                gymnasium=gymnasium.__version__, mujoco=mujoco.__version__)


def load_config(path):
    path = Path(path).resolve()
    config = read_json(path)
    if config.get('format') != FAMILY:
        raise ValueError('Unknown reward benchmark configuration format')
    root = (path.parent / config.get('project_root', '.')).resolve()
    def resolve(value):
        return str((root / value).resolve())
    for key in ('anchor_checkpoint', 'training_data'):
        config[key] = resolve(config[key])
    for source in config['candidates'] + config['pool']['sources']:
        if 'path' in source:
            source['path'] = resolve(source['path'])
        if not re.fullmatch(r'[A-Za-z0-9_-]+', source['id']):
            raise ValueError('IDs must contain only letters, digits, underscore or hyphen')
    for key in ('initial_checkpoint', 'kl_checkpoint'):
        config['rl'][key] = resolve(config['rl'][key])
    for group in (config['candidates'], config['pool']['sources']):
        if not group or len({x['id'] for x in group}) != len(group):
            raise ValueError('Source IDs must be nonempty and unique within each group')
    if not 0 < config['evaluation']['gamma'] < 1:
        raise ValueError('Expected 0 < gamma < 1')
    if config['evaluation']['min_gap'] < 0 or config['evaluation']['hard_gap'] <= config['evaluation']['min_gap']:
        raise ValueError('Expected 0 <= min_gap < hard_gap')
    seeds = config['pool']['reset_seeds']
    if set(seeds) != {'dev', 'test'} or any(not v or len(v) != len(set(v)) for v in seeds.values()):
        raise ValueError('Need unique, nonempty reset seeds for dev and test')
    if set(seeds['dev']) & set(seeds['test']):
        raise ValueError('Development/test reset seeds overlap')
    if any(not isinstance(s, int) or not 0 <= s < 2**31 for v in seeds.values() for s in v):
        raise ValueError('Invalid environment seed')
    if len(config['rl']['seeds']) != len(set(config['rl']['seeds'])) or not config['rl']['seeds']:
        raise ValueError('RL seeds must be nonempty and unique')
    config.pop('project_root', None)
    return config


def load_bc(path, device='cpu'):
    state, actor, reward = engine.load_checkpoint(path, device)
    if state['training_stage'] != 'bc':
        raise ValueError('Reward candidate / anchor must be an unrefined BC checkpoint')
    return state, actor, reward


def reward_definition(state):
    return dict(prior=state['reward_prior'], per_action_scale=state['reward_scale'],
                external_scale=state['config']['reward']['scale'], distribution=state['actor_distribution'],
                architecture=state['actor_architecture'])


def input_record(path):
    return dict(path=str(Path(path).resolve()), sha256=file_digest(path))


def check(config, include_pool=True):
    """Reject accidental data/definition changes before any experiment writes."""
    anchor, _, _ = load_bc(config['anchor_checkpoint'])
    with np.load(config['training_data'], allow_pickle=False) as z:
        train_ids = set(map(int, np.unique(z['episode_id'])))
        train_meta = json.loads(str(z['metadata_json'].item()))
    training_sha = file_digest(config['training_data'])
    baseline = reward_definition(anchor)
    records = []
    role_paths = [config['anchor_checkpoint'], config['rl']['initial_checkpoint'], config['rl']['kl_checkpoint']]
    for item in config['candidates'] + [dict(id=f'role_{i}', path=p) for i, p in enumerate(role_paths)]:
        state, _, _ = load_bc(item['path'])
        provenance = state['pretraining']['provenance']
        if (state['spec'] != anchor['spec'] or provenance['sha256'] != training_sha
                or set(provenance['episode_ids']) != train_ids):
            raise ValueError(f"Data/spec mismatch for {item['id']}; use a separate benchmark for different data")
        if digest(reward_definition(state)) != digest(baseline):
            raise ValueError(f"Reward definition / architecture mismatch: {item['id']}")
        if float(state['config']['gamma']) != config['evaluation']['gamma']:
            raise ValueError('Scoring gamma must match RL gamma')
        if 'updates' in item and state['pretraining']['updates'] != item['updates']:
            raise ValueError('Declared BC training budget differs from checkpoint')
        if 'seed' in item and state['config']['seed'] != item['seed']:
            raise ValueError('Declared BC training seed differs from checkpoint')
        records.append(dict(id=item['id'], **input_record(item['path']),
                            updates=state['pretraining']['updates'], seed=state['config']['seed']))
    paths = {config['training_data']}
    if include_pool:
        paths.update(s['path'] for s in config['pool']['sources'] if 'path' in s)
        paths.update(str(Path(s['path']).with_name('metadata.json')) for s in config['pool']['sources'] if s['type'] == 'hdf5')
    return dict(format=FAMILY, config_digest=digest(config), candidates=records[:len(config['candidates'])],
                inputs=[input_record(p) for p in sorted(paths | set(role_paths) | {s['path'] for s in config['candidates']})],
                train_ids=sorted(train_ids), source_dataset=train_meta['source_dataset'], spec=anchor['spec'],
                reward_definition=baseline, code_hashes=code_hashes(), runtime=runtime())


def verify_inputs(records):
    for row in records:
        if file_digest(row['path']) != row['sha256']:
            raise RuntimeError(f"Input changed: {row['path']}")


def load_policy(path, spec, device='cpu'):
    """Rollout sources may be BC or exported RL policies, never reward candidates."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    if 'training_stage' in state:
        loaded, actor, _ = load_bc(path, device)
    elif state.get('family') in (engine.FAMILY, FAMILY) and 'actor_architecture' in state:
        loaded = state
        actor = build_actor(state['actor_architecture'], state['actor_observation'], state['actor'], device).eval()
    else:
        raise ValueError('Unsupported rollout policy format')
    if loaded['spec'] != spec:
        raise ValueError('Rollout policy environment specification differs')
    return actor.requires_grad_(False)


def environment_config(config):
    state, _, _ = load_bc(config['anchor_checkpoint'])
    return OmegaConf.create(state['config'])
