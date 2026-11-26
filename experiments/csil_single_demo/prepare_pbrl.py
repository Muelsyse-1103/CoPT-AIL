"""Download pinned public PbRL inputs and verify their recorded SHA256 digests."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parents[2]


def sha(path):
    d=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            d.update(chunk)
    return d.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-d4rl',action='store_true',help='Download the original replay and expert HDF5 files too')
    args=parser.parse_args()
    rows=json.loads((Path(__file__).parent/'pbrl_downloads.json').read_text())
    if args.with_d4rl:
        for env in ('hopper-medium-replay-v2','hopper-medium-expert-v2'):
            p=ROOT/'datasets/d4rl'/f'{env}.receipt.json'
            meta=json.loads(p.read_text())
            rows.append(dict(file=p.with_suffix('.hdf5').name.replace('.receipt',''),env=env,
                             url=meta['source_url'],sha256=meta['sha256'],d4rl=True))
    for row in rows:
        if row.get('d4rl'):
            target=ROOT/'datasets/d4rl'/f"{row['env']}.hdf5"
        else:
            env=row['url'].split('/preference_transformer/')[1].split('/')[0]
            target=ROOT/'datasets/preference_transformer'/env/row['file']
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if sha(target)!=row['sha256']:
                raise ValueError(f'Existing file has a different digest: {target}')
            print('verified',target)
            continue
        with tempfile.NamedTemporaryFile(dir=target.parent,suffix='.partial',delete=False) as f:
            temporary=Path(f.name)
        try:
            with urlopen(Request(row['url'],headers={'User-Agent':'CSIL-Hopper-reproduction'}),timeout=60) as source,temporary.open('wb') as output:
                while chunk:=source.read(1024*1024):
                    output.write(chunk)
            if sha(temporary)!=row['sha256']:
                raise ValueError(f'Download digest mismatch: {row["url"]}')
            temporary.rename(target)
            print('downloaded',target)
        finally:
            temporary.unlink(missing_ok=True)


if __name__=='__main__':
    main()
