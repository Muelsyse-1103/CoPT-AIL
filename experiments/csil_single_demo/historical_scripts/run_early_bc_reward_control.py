"""Test the early reward-only candidate with the common frozen-reward protocol."""
import argparse
from pathlib import Path
import shutil

import numpy as np
import torch

import run_single_demo_bc_ablation as bc
import run_bc_reward_rl_ablation as runner
import evaluate_single_demo_bc_ablation as evaluation
from csil_reference.models import build_actor
from reward_benchmark.common import digest, input_record, read_json, verify_inputs, write_json


def initialize(root):
    plan=bc.read_plan(root)
    original=runner.validate_selection(root,plan)
    candidates=[(k,r) for k,r in original['candidates'].items() if r['arm']=='plain' and r['std_factor']==1.
                and k!=original['reward_choice']]
    key,item=max(candidates,key=lambda pair:(pair[1]['window_agreement'],-pair[1]['step']))
    assert item['step'] < original['candidates'][original['reward_choice']]['step']
    chosen=next(r['checkpoint'] for r in item['rows'] if r['seed']==plan['bc_seeds'][0])
    verify_inputs([chosen])
    child=root/'early_reward'
    child.mkdir(exist_ok=True)
    for name in ('plan.json',):
        target=child/name
        if not target.exists():
            shutil.copyfile(root/name,target)
        assert read_json(target)==read_json(root/name)
    payload=dict(plan=plan['signature'],source=input_record(__file__),
        parent_selection=original['signature'], reward_choice=key, rl_candidate=chosen,
        selection_rule='Best development equal-duration window agreement among unscaled plain BC candidates besides the late finalist',
        baseline=plan['anchor'])
    payload['signature']=digest(payload)
    path=child/'selection.json'
    if path.exists() and read_json(path)!=payload:
        raise ValueError('Early reward selection has already been locked')
    if not path.exists():
        write_json(path,payload)
    print('Early reward',key,flush=True)
    return child


def audit(root):
    plan=bc.read_plan(root)
    child=root/'early_reward'
    choice=runner.validate_selection(child,plan)
    original=runner.validate_selection(root,plan)
    assert choice['parent_selection']==original['signature']
    group=original['candidates'][choice['reward_choice']]
    cfg,_,train,holdout,*_=bc.engine.prepare(bc.config(plan,0))
    split=evaluation.audit_data(plan,'test')
    rows=[]
    for row in group['rows']:
        verify_inputs([row['checkpoint']])
        _,actor,reward=bc.engine.load_checkpoint(row['checkpoint']['path'])
        d=bc.diagnostics(cfg,actor,train,holdout,plan['confirm_reset'],plan['eval_episodes'])
        rows.append(dict(seed=row['seed'],checkpoint=row['checkpoint'],reward=evaluation.reward_audit(reward,split),**d))
    write_json(root/'early_bc_confirmation.json',dict(candidate=choice['reward_choice'],rows=rows,table=evaluation.summarize(rows)))


def confirm(root):
    plan=bc.read_plan(root)
    child=root/'early_reward'
    choice=runner.validate_selection(child,plan)
    cfg=bc.config(plan,0)
    rows=[]
    for seed in plan['rl_seeds']:
        directory=child/'rl/candidate'/f's{seed}'
        base=root/'rl/baseline'/f's{seed}'
        s=read_json(directory/'summary.json')
        p=read_json(directory/'protocol.json')
        other=read_json(base/'summary.json')
        base_protocol=read_json(base/'protocol.json')
        assert s['signature']==p['signature'] and s['step']==plan['rl_steps'] and s['complete']
        assert p['selection']==choice['signature'] and digest({k:v for k,v in p.items() if k!='signature'})==p['signature']
        assert p['native']==base_protocol['native']
        assert p['native']['protocol']['train']['episode_ids']==[987]
        verify_inputs(p['inputs'])
        for key in ('initial_actor_digest','reference_digest','initial_critic_digest'):
            assert s[key]==other[key]
        assert s['reward_digest']!=other['reward_digest'] and s['reward_unchanged'] and s['reference_unchanged']
        assert set(s['replay_fields'])=={'obs','actions','next_obs','terminated','truncated'}
        path=directory/'policy.pt'
        state=torch.load(path,map_location='cpu',weights_only=True)
        assert state['roles']==s['roles'] and state['step']==plan['rl_steps']
        actor=build_actor(state['actor_architecture'],state['actor_observation'],state['actor']).eval()
        d={mode:bc.rollout(cfg,actor,mode=='stochastic',plan['rl_confirm_reset'],plan['eval_episodes'])
            for mode in ('deterministic','stochastic')}
        rows.append(dict(arm='early',seed=seed,policy=input_record(path),**d))
    table={mode:{key:float(np.mean([r[mode][key] for r in rows]))
        for key in ('return_mean','fall_by_50','healthy_full','forward_mean','length_mean')}
        for mode in ('deterministic','stochastic')}
    write_json(root/'early_rl_confirmation.json',dict(selection=choice['signature'],rows=rows,table=table))
    print(table,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('init','audit','confirm'))
    p.add_argument('--output',type=Path,default=bc.DEFAULT)
    a=p.parse_args()
    torch.set_num_threads(1)
    {'init':initialize,'audit':audit,'confirm':confirm}[a.command](a.output.resolve())
