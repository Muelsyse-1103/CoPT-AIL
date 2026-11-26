"""Run matched RL on a baseline reward and a single-demo BC finalist."""
import argparse
from pathlib import Path

import numpy as np
import torch

import run_single_demo_bc_ablation as bc
from agent.coherent import Replay, mixed_batch
from csil_reference.models import build_actor
from reward_benchmark.common import code_hashes, digest, input_record, read_json, verify_inputs, write_json
from reward_benchmark.learner import DecoupledLearner
from scripts import csil_experiment as shared
from wrappers.fixed_bc_wrapper import make_bc_env, module_digest

ARMS = ('baseline','candidate')


def validate_selection(root, plan):
    result=read_json(root/'selection.json')
    if (result['plan']!=plan['signature'] or
            digest({k:v for k,v in result.items() if k!='signature'})!=result['signature']):
        raise ValueError('Invalid BC selection receipt')
    verify_inputs([result['source'],result['rl_candidate']])
    return result


def prepare(root, arm, seed, smoke=False):
    plan=bc.read_plan(root)
    assert smoke==plan['smoke'] and seed in plan['rl_seeds']
    selection=validate_selection(root,plan)
    source=plan['anchor'] if arm=='baseline' else selection['rl_candidate']
    cfg=bc.config(plan,seed)
    cfg.holdout=None
    cfg.rl.steps, cfg.rl.checkpoint_every = plan['rl_steps'], plan['rl_interval']
    cfg.eval.interval, cfg.eval.seed, cfg.eval.episodes = plan['rl_interval'], plan['rl_reset'], plan['eval_episodes']
    cfg.rl.beta_ratio, cfg.rl.actor_lr, cfg.rl.refine_reward = .01, .0001, False
    if smoke:
        cfg.rl.batch_size, cfg.train.batch, cfg.rl.critic_hidden_dim = 16,16,16
        cfg.rl.critic_pretrain, cfg.rl.learn_after, cfg.rl.replay_capacity = 2,1,64
        cfg.rl.freeze_check_every=1
    cfg,spec,train,_,_,_,native=bc.engine.prepare(cfg)
    assert train['provenance']['episode_ids']==[987] and len(train['dataset'])==1000
    _,actor,_=bc.engine.load_checkpoint(plan['anchor']['path'])
    state,_,reward=bc.engine.load_checkpoint(source['path'])
    assert state['spec']==spec and state['pretraining']['provenance']['episode_ids']==[987]
    assert state['pretraining']['provenance']['sha256']==plan['expert']['sha256']
    assert state['reward_prior']=='uniform' and reward.scale==1/3
    roles=dict(reward=source,initial_actor=plan['anchor'],kl_reference=plan['anchor'])
    inputs=[plan['anchor'],plan['expert'],source,input_record(__file__),input_record(root/'selection.json')]
    receipt=dict(spec=spec,inputs=inputs,code_hashes=code_hashes())
    contract=dict(format='single-demo-bc-reward-rl-v1', plan=plan['signature'], arm=arm,
        selection=selection['signature'], roles=roles, native=native, inputs=inputs)
    contract['signature']=digest(contract)
    return cfg,receipt,train,(actor,actor,reward),contract


def train(root,arm,seed,resume=False):
    plan=bc.read_plan(root)
    cfg,receipt,expert,roles,contract=prepare(root,arm,seed,plan['smoke'])
    directory=root/'rl'/arm/f's{seed}'
    directory.mkdir(parents=True,exist_ok=True)
    last=directory/'last.pt'
    if last.exists() and not resume:
        raise FileExistsError('Use --resume for the same RL protocol')
    shared.seed_all(seed+707)
    learner=DecoupledLearner(*roles,bc.engine.learner_config(cfg))
    initial=dict(initial_actor_digest=module_digest(learner.actor),
        initial_critic_digest=module_digest(learner.critic),reference_digest=learner.reference_digest,
        reward_digest=learner.initial_reward_digest)
    shared.seed_all(seed+909)
    spec=receipt['spec']
    replay=Replay(int(cfg.rl.replay_capacity),spec['obs_dim'],len(spec['action_low']),seed+2001)
    rng=np.random.default_rng(seed+2002)
    step, rows, resumes = 0, [], 0
    if last.exists():
        saved=torch.load(last,map_location='cpu',weights_only=False)
        if saved['signature']!=contract['signature']:
            raise ValueError('RL resume contract differs')
        learner.load_state_dict(saved['learner'])
        replay.load_state_dict(saved['replay'])
        rng.bit_generator.state=saved['rng']
        shared.restore_rng(saved['global_rng'])
        step, rows, resumes = saved['step'], saved['rows'], saved['resumes']+1
    else:
        examples={k:v.clone() for k,v in expert['tensors'].items()}
        unknown=~examples['next_action_known']
        with torch.no_grad():
            examples['next_actions'][unknown]=learner.reference.deterministic(examples['next_obs'][unknown])
        for _ in range(int(cfg.rl.critic_pretrain)):
            idx=torch.as_tensor(rng.integers(len(examples['obs']),size=int(cfg.train.batch)))
            learner.pretrain_step(shared.subset(examples,idx))
        learner.finish_pretraining()
    write_json(directory/'protocol.json',contract)

    def evaluate_and_save():
        with shared.preserved_rng():
            rows.append(dict(step=step,**{mode:bc.rollout(cfg,learner.actor,mode=='stochastic',plan['rl_reset'],
                plan['eval_episodes']) for mode in ('deterministic','stochastic')}))
        learner.verify_frozen()
        verify_inputs(receipt['inputs'])
        if code_hashes()!=receipt['code_hashes']:
            raise RuntimeError('RL learner sources changed')
        shared.torch_write(last,dict(signature=contract['signature'],learner=learner.state_dict(),
            replay=replay.state_dict(),rng=rng.bit_generator.state,global_rng=shared.rng_state(),
            step=step,rows=rows,resumes=resumes))
        shared.torch_write(directory/'policy.pt',dict(actor=learner.actor.state_dict(),
            actor_architecture=learner.actor.architecture_settings(),actor_observation=learner.actor.observation_settings(),
            step=step,spec=spec,roles=contract['roles']))
        result=dict(signature=contract['signature'],complete=step==plan['rl_steps'],step=step,rows=rows,
            updates=learner.updates,resumes=resumes,replay_fields=list(replay.arrays),
            reference_unchanged=True,reward_unchanged=True,roles=contract['roles'],**initial)
        write_json(directory/'summary.json',result)
        print(arm,seed,step,'det',round(rows[-1]['deterministic']['return_mean'],1),
            'sto',round(rows[-1]['stochastic']['return_mean'],1),flush=True)
        return result

    if not rows:
        evaluate_and_save()
    env=make_bc_env(cfg)
    result=None
    try:
        obs,_=env.reset(seed=seed+300000+step)
        while step<plan['rl_steps']:
            with torch.no_grad():
                action=learner.actor.sample(torch.as_tensor(obs,dtype=torch.float32)[None])[0][0].numpy()
            next_obs,_,terminated,truncated,_=env.step(action)
            replay.add(obs,action,next_obs,terminated,truncated)
            step+=1
            obs=env.reset()[0] if terminated or truncated else next_obs
            if step>=cfg.rl.learn_after:
                for _ in range(int(cfg.rl.updates_per_step)):
                    batch=mixed_batch(replay,expert['tensors'],int(cfg.rl.batch_size),float(cfg.rl.demo_fraction),rng,cfg.device)
                    idx=torch.as_tensor(rng.integers(len(expert['dataset']),size=int(cfg.train.batch)))
                    learner.update(batch,shared.subset(expert['tensors'],idx))
            if step%plan['rl_interval']==0 or step==plan['rl_steps']:
                result=evaluate_and_save()
    finally:
        env.close()
    if result is None:
        result=read_json(directory/'summary.json')
    assert result['complete'] and result['step']==plan['rl_steps']
    assert result['reference_unchanged'] and result['reward_unchanged']
    assert set(result['replay_fields'])=={'obs','actions','next_obs','terminated','truncated'}


def confirm(root):
    plan=bc.read_plan(root)
    selection=validate_selection(root,plan)
    cfg=bc.config(plan,0)
    rows=[]
    for seed in plan['rl_seeds']:
        native = {}
        for arm in ARMS:
            directory=root/'rl'/arm/f's{seed}'
            s=read_json(directory/'summary.json')
            p=read_json(directory/'protocol.json')
            assert s['signature']==p['signature']
            assert digest({k:v for k,v in p.items() if k!='signature'})==p['signature']
            verify_inputs(p['inputs'])
            assert p['selection']==selection['signature'] and p['native']['protocol']['train']['episode_ids']==[987]
            assert s['complete'] and s['step']==plan['rl_steps']
            assert s['reference_unchanged'] and s['reward_unchanged']
            assert set(s['replay_fields'])=={'obs','actions','next_obs','terminated','truncated'}
            native[arm]=s
            path=directory/'policy.pt'
            state=torch.load(path,map_location='cpu',weights_only=True)
            assert state['roles']==s['roles'] and state['step']==plan['rl_steps']
            actor=build_actor(state['actor_architecture'],state['actor_observation'],state['actor']).eval()
            d={mode:bc.rollout(cfg,actor,mode=='stochastic',plan['rl_confirm_reset'],plan['eval_episodes'])
                for mode in ('deterministic','stochastic')}
            rows.append(dict(arm=arm,seed=seed,policy=input_record(path),**d))
        for k in ('initial_actor_digest','reference_digest','initial_critic_digest'):
            assert native['baseline'][k]==native['candidate'][k]
        # Critic SARSA uses the assigned reward, so this equality refers to the
        # random initial critic before SARSA, as recorded by the native runner.
        assert native['baseline']['reward_digest']!=native['candidate']['reward_digest']
    table={}
    for arm in ARMS:
        group=[r for r in rows if r['arm']==arm]
        table[arm]={mode:{key:float(np.mean([r[mode][key] for r in group]))
            for key in ('return_mean','fall_by_50','healthy_full','forward_mean','length_mean')}
            for mode in ('deterministic','stochastic')}
    write_json(root/'rl_confirmation.json',dict(selection=selection['signature'],rows=rows,table=table))
    print(table,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('train','confirm'))
    p.add_argument('--output',type=Path,default=bc.DEFAULT)
    p.add_argument('--arm',choices=ARMS)
    p.add_argument('--seed',type=int)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.command=='train':
        train(a.output.resolve(),a.arm,a.seed,a.resume)
    else:
        confirm(a.output.resolve())
