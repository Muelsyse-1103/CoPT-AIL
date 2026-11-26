"""Prepare pinned Hopper preference/replay data and optional Minari caches."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import tempfile
import urllib.request

REVISION = '8037b84c57c10383cc7b628a39c4f66b7e16358b'
BASE = f'https://raw.githubusercontent.com/jhejna/inverse-preference-learning/{REVISION}/datasets/preference_transformer/hopper-medium-replay-v2/'
FILES = {
    'num500_script_train.npz': '4d321efc4e2ef49f1f0aac35b242a3172af2597e86aa715b4140624885e1649a',
    'num500_script_eval.npz': '64d701b577837283d482a4a97bec9710fb0c392a969bec813810e12e3028eddf',
    'num500_human_train.npz': 'c6220908e6e4e4520f795aeba7cbbef7e722b8bf62e6ef53ff93b23a60dccda9',
    'num500_human_eval.npz': '508b2e31e98be59e1222fb18045fe8662ff740de87eb862bb11806655c38a069',
}
ROOT = Path(__file__).resolve().parents[1]
D4RL_URL = 'https://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/hopper_medium_replay-v2.hdf5?download=1'
D4RL_SHA256 = 'e121c5f7c9857a307baa9edc6a2c3b48e85fedb9ac316ecddd0f48ca7ef4e39b'


def file_sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            value.update(chunk)
    return value.hexdigest()


def prepare_replay(path):
    path = Path(path)
    if path.exists():
        if file_sha256(path) != D4RL_SHA256:
            raise ValueError('Existing D4RL replay hash differs; file preserved')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.partial', delete=False) as output:
                temporary = Path(output.name)
                request = urllib.request.Request(D4RL_URL, headers={'User-Agent': 'BC-reward-evaluation'})
                with urllib.request.urlopen(request, timeout=40) as response:
                    count, announced = 0, 0
                    while True:
                        block = response.read(1024*1024)
                        if not block:
                            break
                        output.write(block)
                        count += len(block)
                        if count > 80_000_000:
                            raise ValueError('Unexpectedly large D4RL response')
                        if count-announced >= 10*1024*1024:
                            print(f'D4RL downloaded {count} bytes', flush=True)
                            announced = count
            if file_sha256(temporary) != D4RL_SHA256:
                raise ValueError('Downloaded D4RL replay hash differs')
            temporary.rename(path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    print(f'Verified D4RL replay: {path}', flush=True)


def prepare_minari(cache, plan_path):
    import h5py
    cache = Path(cache).resolve()
    plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    for source in plan['groups'].values():
        dataset_id = source['dataset_id']
        path = cache/dataset_id/'data/main_data.hdf5'
        if not path.is_file() or not (path.parent/'metadata.json').is_file():
            os.environ['MINARI_DATASETS_PATH'] = str(cache)
            try:
                import minari
            except ImportError as error:
                raise RuntimeError('Missing Minari cache. Copy the local cache or install requirements-expert-data.txt') from error
            minari.load_dataset(dataset_id, download=True)
        if file_sha256(path) != source['sha256']:
            raise ValueError(f'Minari corpus differs from the fixed ID plan: {dataset_id}')
        with h5py.File(path, 'r') as data:
            for number in source['evaluation']+source['reserved']:
                if f'episode_{number}' not in data:
                    raise ValueError('Missing Minari episode ID')
        print(f'Verified Minari cache: {dataset_id}', flush=True)


def run(output):
    output = Path(output)
    receipts = {}
    for name, expected in FILES.items():
        path = output/name
        if path.exists():
            payload = path.read_bytes()
        else:
            with urllib.request.urlopen(BASE+name, timeout=60) as response:
                payload = response.read(9_000_000)
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected:
            raise ValueError(f'Hash mismatch; existing file preserved: {name}')
        output.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open('xb') as stream:
                stream.write(payload)
        receipts[name] = dict(url=BASE+name, bytes=len(payload), sha256=actual)
        print(f'Verified {name}: {len(payload)} bytes', flush=True)
    receipt = output/'reward_eval_download_receipt.json'
    value = dict(revision=REVISION, files=receipts)
    if receipt.exists():
        if json.loads(receipt.read_text(encoding='utf-8')) != value:
            raise ValueError('Existing download receipt differs; preserved')
    else:
        with receipt.open('x', encoding='utf-8') as stream:
            stream.write(json.dumps(value, indent=2)+'\n')
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]/
                        'datasets/preference_transformer/hopper-medium-replay-v2')
    parser.add_argument('--d4rl', action='store_true', help='Also prepare the original 75.9 MB D4RL replay')
    parser.add_argument('--d4rl-output', type=Path, default=ROOT/'datasets/d4rl/hopper-medium-replay-v2.hdf5')
    parser.add_argument('--minari', action='store_true', help='Verify/retrieve the two Hopper-v5 caches')
    parser.add_argument('--minari-cache', type=Path, default=ROOT/'experts/minari_cache')
    parser.add_argument('--minari-plan', type=Path, default=ROOT/'conf/eval/bc_reward_hopper_dev_20261101.json')
    args = parser.parse_args()
    run(args.output)
    if args.d4rl:
        prepare_replay(args.d4rl_output)
    if args.minari:
        prepare_minari(args.minari_cache, args.minari_plan)
