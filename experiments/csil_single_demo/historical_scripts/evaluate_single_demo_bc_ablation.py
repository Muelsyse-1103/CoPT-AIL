"""Choose a BC reward on development data, then independently confirm it."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from scipy.spatial import cKDTree
import torch

import run_single_demo_bc_ablation as bc
from analyze_single_demo_csil import action_scores, csv_write, score
from reward_benchmark.common import digest, input_record, read_json, verify_inputs, write_json
from reward_benchmark.pool import load_pool


def agreement(actual, learned):
    if not len(actual):
        raise ValueError('No matched preference pairs')
    return float(np.mean(np.where(np.abs(learned)<=1e-8,.5,actual*learned>0)))


def audit_data(plan, split):
    pool, values = load_pool(bc.POOL)
    # Fixed windows share duration, are healthy throughout, and retain observed actions.
    horizon = 50
    windows, valid_ids = [], []
    factual_obs, factual_actions, labels, lengths = [], [], [], []
    for i,row in enumerate(pool['rows']):
        if row['split'] != split or row.get('episode_id') == plan['episode']:
            continue
        start, end = values['offsets'][i:i+2]
        ids = np.arange(start,end)
        valid_ids.append(ids)
        factual_obs.append(values['obs'][ids])
        factual_actions.append(values['actions'][ids])
        labels.append(float(values['true_rewards'][ids].sum()))
        lengths.append(end-start)
        for t in range(start,end-horizon+1,horizon):
            window = np.arange(t,t+horizon)
            if values['terminated'][window].any():
                continue
            total = float(values['true_rewards'][window].sum())
            windows.append((row['uid'], t-start, total, window))
    rng = np.random.default_rng(19441)
    # Comparable start phase, with both windows coming from different trajectories.
    pairs = [(i,j) for i,j in combinations(range(len(windows)),2)
             if windows[i][0]!=windows[j][0] and abs(windows[i][1]-windows[j][1])<=50
             and abs(windows[i][2]-windows[j][2])>5.]
    if not pairs:
        raise ValueError('No equal-length windows with sufficient true return difference')
    i, j = np.asarray(pairs).T
    window_returns = np.array([w[2] for w in windows])
    indices = np.stack([w[3] for w in windows])
    obs, actions = values['obs'][indices], values['actions'][indices]
    labels = np.asarray(labels)
    offsets = np.r_[0,np.cumsum(lengths)]
    p,q = np.triu_indices(len(labels),1)
    valid = abs(labels[p]-labels[q])>5.
    p,q = p[valid],q[valid]
    valid_indices = np.concatenate(valid_ids)
    with np.load(plan['expert']['path'],allow_pickle=False) as data:
        train_obs, train_act = data['obs'].astype(np.float32), data['actions'].astype(np.float32)
    _, anchor, _ = bc.engine.load_checkpoint(plan['anchor']['path'])
    mu, sd = anchor.observation_mean.numpy(), anchor.observation_std.numpy()
    train_z = (train_obs-mu)/sd
    divisor = np.sqrt(train_obs.shape[1])
    ticks = np.arange(len(train_z))
    holdout_dist = []
    for start in range(0,len(train_z),100):
        fold = (ticks>=start)&(ticks<start+100)
        kept = (ticks<start-25)|(ticks>=start+125)
        holdout_dist.extend(cKDTree(train_z[kept]).query(train_z[fold])[0]/divisor)
    threshold = float(np.quantile(holdout_dist,.95))
    distance = cKDTree(train_z).query((values['obs'][valid_indices]-mu)/sd)[0]/divisor
    far = valid_indices[distance>threshold]
    if not len(far):
        raise ValueError('No common low-coverage states above the fixed cutoff')
    far = rng.choice(far,min(len(far),192),replace=False)
    expert_ids = np.linspace(0,len(train_obs)-1,192,dtype=int)
    expert_act = train_act[expert_ids]
    altered = np.clip(expert_act[:,None] + rng.normal(0,.15,(len(expert_ids),12,train_act.shape[1])).astype(np.float32),-1,1)
    uniform = rng.uniform(-1,1,(96,train_act.shape[1])).astype(np.float32)
    return dict(split=split, horizon=horizon, windows=len(windows), window_i=i, window_j=j,
        window_delta=window_returns[i]-window_returns[j], obs=obs, actions=actions,
        factual_obs=np.concatenate(factual_obs), factual_actions=np.concatenate(factual_actions),
        factual_lengths=np.array(lengths), factual_offsets=offsets, factual_i=p, factual_j=q, factual_delta=labels[p]-labels[q],
        threshold=threshold, far_obs=values['obs'][far], far_actual=values['actions'][far], uniform=uniform,
        expert_obs=train_obs[expert_ids], expert_act=expert_act, altered=altered,
        discount=.99**np.arange(horizon))


@torch.inference_mode()
def reward_audit(reward,data):
    n,h,d = data['obs'].shape
    windows = score(reward,data['obs'].reshape(n*h,d),data['actions'].reshape(n*h,-1)).reshape(n,h)
    returns = windows @ data['discount']
    learned = returns[data['window_i']]-returns[data['window_j']]
    raw = score(reward,data['factual_obs'],data['factual_actions'])
    traj_returns = np.array([np.dot(raw[a:b],.99**np.arange(b-a))
        for a,b in zip(data['factual_offsets'][:-1],data['factual_offsets'][1:])])
    p,q = data['factual_i'],data['factual_j']
    uniform = action_scores(reward,data['far_obs'],data['uniform'])
    observed = score(reward,data['far_obs'],data['far_actual'])
    expert = score(reward,data['expert_obs'],data['expert_act'])
    margin = expert[:,None]-action_scores(reward,data['expert_obs'],data['altered'])
    return dict(window_agreement=agreement(data['window_delta'],learned),window_pairs=len(learned),
        trajectory_agreement=agreement(data['factual_delta'],traj_returns[p]-traj_returns[q]),trajectory_pairs=len(p),
        length_baseline=agreement(data['factual_delta'],data['factual_lengths'][p]-data['factual_lengths'][q]),
        far_p01=float(np.quantile(uniform,.01)),far_abs_p95=float(np.quantile(abs(uniform),.95)),
        far_range=float(np.median(np.quantile(uniform,.95,axis=1)-np.quantile(uniform,.05,axis=1))),
        far_actual_p05=float(np.quantile(observed,.05)),far_actual_negative=float(np.mean(observed<0)),
        expert_margin=float(np.mean(margin)),expert_win=float(np.mean((margin>1e-8)+.5*(np.abs(margin)<=1e-8))))


def summarize(rows):
    def metric(group,key):
        return float(np.mean([r[group][key] for r in rows]))
    return dict(deterministic=metric('deterministic','return_mean'),stochastic=metric('stochastic','return_mean'),
        early=metric('stochastic','fall_by_50'),healthy=metric('stochastic','healthy_full'),
        forward=metric('stochastic','forward_mean'),train_rmse=metric('train','rmse'),
        holdout_rmse=metric('holdout','rmse'),nll=metric('holdout','nll'),std=metric('holdout','std'),
        **{key:metric('reward',key) for key in rows[0].get('reward',{})})


def selection(output):
    plan=bc.read_plan(output)
    split = audit_data(plan,'dev')
    bc_rows = []
    roots={output:plan}
    extension=output/'weak_l2'
    if (extension/'plan.json').exists():
        weak=bc.read_plan(extension)
        assert weak['parent_signature']==plan['signature']
        verify_inputs([weak['extension']])
        roots[extension]=weak
    arms={arm:weight for p in roots.values() for arm,weight in p['arms'].items()}
    for root,recipe in roots.items():
        for arm in recipe['arms']:
            for seed in plan['bc_seeds']:
                status=read_json(root/'bc'/arm/f's{seed}/summary.json')
                assert status['complete'] and [r['step'] for r in status['rows']]==plan['snapshots']
                for r in status['rows']:
                    verify_inputs([r['checkpoint']])
                    s,_,reward=bc.engine.load_checkpoint(r['checkpoint']['path'])
                    assert s['pretraining']['provenance']['episode_ids']==[987]
                    assert s['pretraining']['provenance']['sha256']==plan['expert']['sha256']
                    r['reward']=reward_audit(reward,split)
                    bc_rows.append(r)
    bc_table=[dict(arm=arm,step=step,**summarize([r for r in bc_rows if r['arm']==arm and r['step']==step]))
              for arm in arms for step in plan['snapshots']]
    selected = {arm:max((r for r in bc_table if r['arm']==arm),key=lambda r:(r['stochastic'],-r['early'],-r['step']))['step']
                for arm in arms}
    cfg,_,train,holdout,*_=bc.engine.prepare(bc.config(plan,plan['bc_seeds'][0]))
    candidates={}
    anchor_path=plan['anchor']['path']
    _, anchor, reward = bc.engine.load_checkpoint(anchor_path)
    anchor_row=dict(checkpoint=plan['anchor'],reward=reward_audit(reward,split),
                    **bc.diagnostics(cfg,anchor,train,holdout,plan['dev_reset'],plan['eval_episodes']))
    for arm in arms:
        steps={selected[arm]}
        if arm=='plain':
            early_steps=[r for r in bc_table if r['arm']==arm]
            reward_step=max(early_steps,key=lambda r:(r['window_agreement'],r['expert_win'],-r['step']))['step']
            steps.add(reward_step)
        for step in sorted(steps):
            for factor in plan['std_factors']:
                key=f'{arm}_u{step}_std{round(factor*10):02}'
                rows=[]
                for r in bc_rows:
                    if r['arm']!=arm or r['step']!=step:
                        continue
                    if factor==1:
                        candidate=r
                    else:
                        _,actor,reward=bc.calibrated(r['checkpoint']['path'],factor)
                        diag=bc.diagnostics(cfg,actor,train,holdout,plan['dev_reset'],plan['eval_episodes'],('stochastic',))
                        candidate=dict(r,**diag)
                        candidate['reward']=reward_audit(reward,split)
                    rows.append(candidate)
                candidates[key]=dict(arm=arm,step=step,std_factor=factor,rows=rows,**summarize(rows))
    anchor_mean=summarize([anchor_row])
    plain = next(r for r in bc_table if r['arm']=='plain' and r['step']==selected['plain'])
    # Avoid selecting an OOD-flat but unusable density; thresholds are development-only.
    feasible=[(k,r) for k,r in candidates.items() if
              r['stochastic']>=.85*plain['stochastic'] and r['early']<=plain['early']+.125
              and r['expert_win']>=anchor_mean['expert_win']-.03]
    if not feasible:
        feasible=[(k,r) for k,r in candidates.items() if r['arm']=='plain' and r['std_factor']==1]
    actor_key=max(candidates,key=lambda k:(candidates[k]['stochastic'],-candidates[k]['early']))
    reward_key=max(feasible,key=lambda item:(item[1]['window_agreement'],item[1]['far_p01'],item[1]['stochastic']))[0]
    finalist=candidates[reward_key]
    # BC seed 0 is preassigned for the reward contrast, never picked by return.
    chosen=next(r for r in finalist['rows'] if r['seed']==plan['bc_seeds'][0])
    path=output/'rl_candidate.pt'
    if finalist['std_factor']!=1:
        state,actor,_=bc.calibrated(chosen['checkpoint']['path'],finalist['std_factor'])
        adjusted=OmegaConf.create(state['config'])
        adjusted.csil.prior_variance=actor.settings.prior_variance
        meta=state['pretraining']
        bc.shared.torch_write(path,bc.engine.export_checkpoint(actor,adjusted,state['spec'],meta['provenance'],
            meta['updates'],meta['requested_updates']))
        bc.engine.load_checkpoint(path)
    else:
        import shutil
        shutil.copyfile(chosen['checkpoint']['path'],path)
    result=dict(plan=plan['signature'],source=input_record(__file__),arms=arms,
        raw_checkpoints=[r['checkpoint'] for r in bc_rows],bc_table=bc_table,early_stops=selected,
        baseline=anchor_row,baseline_mean=anchor_mean,candidates=candidates,actor_choice=actor_key,reward_choice=reward_key,
        feasible=[k for k,_ in feasible],rl_candidate=input_record(path),
        audit=dict(threshold=split['threshold'],far_states=len(split['far_obs']),windows=split['windows'],
            window_pairs=len(split['window_delta']),trajectory_pairs=len(split['factual_delta'])))
    result['signature']=digest(result)
    write_json(output/'selection.json',result)
    csv_write(output/'bc_sweep.csv',bc_table)
    csv_write(output/'bc_variance.csv',[dict(candidate=k,**{a:b for a,b in r.items() if a!='rows'}) for k,r in candidates.items()])
    print('BC choices',selected,'actor',actor_key,'reward',reward_key,'eligible',len(feasible),flush=True)
    return result


def confirmation(output):
    plan=bc.read_plan(output)
    chosen=read_json(output/'selection.json')
    assert chosen['plan']==plan['signature'] and digest({k:v for k,v in chosen.items() if k!='signature'})==chosen['signature']
    verify_inputs([chosen['rl_candidate'],chosen['source']])
    split=audit_data(plan,'test')
    cfg,_,train,holdout,*_=bc.engine.prepare(bc.config(plan,plan['bc_seeds'][0]))
    groups={'anchor':dict(rows=[chosen['baseline']],std_factor=1.)}
    for arm,step in chosen['early_stops'].items():
        name=f'{arm}_u{step}_std10'
        groups[name]=chosen['candidates'][name]
    for name in {chosen['actor_choice'],chosen['reward_choice']}:
        groups[name]=chosen['candidates'][name]
    # Keep all three fixed-mean variance controls in the independent comparison.
    best=chosen['candidates'][chosen['actor_choice']]
    for key,row in chosen['candidates'].items():
        if (row['arm'],row['step'])==(best['arm'],best['step']):
            groups[key]=row
    rows=[]
    for key,group in groups.items():
        for r in group['rows']:
            verify_inputs([r['checkpoint']])
            _,actor,reward=bc.calibrated(r['checkpoint']['path'],group['std_factor'])
            metrics=bc.diagnostics(cfg,actor,train,holdout,plan['confirm_reset'],plan['eval_episodes'])
            rows.append(dict(candidate=key,seed=r.get('seed',0),step=r.get('step',4000),
                factor=group['std_factor'],checkpoint=r['checkpoint'],reward=reward_audit(reward,split),**metrics))
    table={key:summarize([r for r in rows if r['candidate']==key]) for key in groups}
    write_json(output/'bc_confirmation.json',dict(selection=chosen['signature'],rows=rows,table=table,
        audit=dict(far_states=len(split['far_obs']),windows=split['windows'],window_pairs=len(split['window_delta']))))
    csv_write(output/'bc_confirmation.csv',[dict(candidate=k,**r) for k,r in table.items()])
    for k,row in table.items():
        print(k,round(row['deterministic'],1),round(row['stochastic'],1),round(row['early'],3),
              round(row['window_agreement'],3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('select','confirm'))
    p.add_argument('--output',type=Path,default=bc.DEFAULT)
    a=p.parse_args()
    torch.set_num_threads(1)
    {'select':selection,'confirm':confirmation}[a.command](a.output.resolve())
