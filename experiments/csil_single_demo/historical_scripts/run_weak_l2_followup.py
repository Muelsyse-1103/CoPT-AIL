"""Test weaker mean-network L2 after the first sweep showed underfitting."""
import argparse
from pathlib import Path

import torch

import run_single_demo_bc_ablation as bc
from reward_benchmark.common import digest, input_record, read_json, write_json

ARMS = {'l2_1e6': .000001, 'l2_1e5': .00001}


def initialize(root):
    parent = bc.read_plan(root)
    out = root/'weak_l2'
    out.mkdir(exist_ok=True)
    plan = dict(parent, arms=ARMS, parent_signature=parent['signature'],
                extension=input_record(__file__))
    plan['signature'] = digest({k:v for k,v in plan.items() if k!='signature'})
    path = out/'plan.json'
    if path.exists() and read_json(path)!=plan:
        raise ValueError('Weak L2 follow-up already has a different protocol')
    write_json(path,plan)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('init','train'))
    p.add_argument('--output',type=Path,default=bc.DEFAULT)
    p.add_argument('--arm',choices=ARMS)
    p.add_argument('--seed',type=int)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(1)
    directory=initialize(a.output.resolve())
    if a.command=='train':
        bc.train(directory,a.arm,a.seed,a.resume)
