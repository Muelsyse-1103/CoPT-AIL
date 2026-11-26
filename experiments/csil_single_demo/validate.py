"""Validate the published files, reward checkpoints and reported result tables."""

import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def main():
    manifest=json.loads((Path(__file__).parent/'publication_manifest.json').read_text(encoding='utf-8'))
    for row in manifest['files']:
        path=ROOT/row['path']
        data=path.read_bytes()
        if len(data)!=row['bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:
            raise ValueError(f'Published file differs from its manifest: {path}')
    with gzip.open(ROOT/'artifacts/csil_same_state_windows_20261115/pairs.csv.gz','rt',encoding='utf-8',newline='') as f:
        assert sum(1 for _ in csv.DictReader(f))==16128
    with (ROOT/'artifacts/csil_pbrl_score_relationship_20261116/segments.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==1193
    truth=json.loads((ROOT/'artifacts/csil_pbrl_score_relationship_20261116/results.json').read_text())
    from scipy.stats import spearmanr
    from csil_reference.experiment import load_checkpoint
    for corpus, info in truth['datasets'].items():
        selected=[r for r in rows if r['corpus']==corpus]
        assert len(selected)==info['unique_segments']
        for model in ('bc2750','bc4000'):
            rho=spearmanr([float(r['true_return']) for r in selected],
                          [float(r[f'{model}_reward_mean']) for r in selected]).statistic
            assert abs(rho-info['models'][model]['spearman_return'])<1e-12
    for name in ('bc2750','bc4000'):
        state,_,_=load_checkpoint(Path(__file__).parent/'checkpoints'/f'{name}.pt')
        assert state['pretraining']['provenance']['episode_ids']==[987]
        assert state['pretraining']['updates']==int(name[2:])
    print(f"Verified {len(manifest['files'])} published files, two rewards, 16,128 pairs and 1,193 PbRL segments.")


if __name__=='__main__':
    main()
