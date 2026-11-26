"""Continue the paired frozen-reward study from verified online checkpoints."""
import argparse
from pathlib import Path

import numpy as np
import torch

import run_bc_reward_rl_ablation as original
from run_single_demo_bc_ablation import HERE, rollout
from agent.coherent import Replay, mixed_batch
from reward_benchmark.common import code_hashes, digest, input_record, read_json, verify_inputs, write_json
from reward_benchmark.learner import DecoupledLearner
from scripts import csil_experiment as shared
from wrappers.fixed_bc_wrapper import make_bc_env, module_digest

SOURCE = original.bc.DEFAULT
OUTPUT = HERE/'single_demo_rl_50k_20261114'
ARMS = ('bc4000','bc400')


def origin(source, arm, smoke):
    if arm=='bc4000':
        return source,'baseline'
    return (source if smoke else source/'early_reward'),'candidate'


def plan_at(output):
    plan=read_json(output/'plan.json')
    assert digest({k:v for k,v in plan.items() if k!='signature'})==plan['signature']
    verify_inputs(plan['inputs'])
    assert code_hashes()==plan['code_hashes']
    return plan


def initialize(source,output,smoke=False):
    parent=original.bc.read_plan(source)
    assert parent['smoke']==smoke
    inputs=[input_record(__file__),parent['expert'],parent['anchor']]
    jobs={}
    for arm in ARMS:
        root,role=origin(source,arm,smoke)
        jobs[arm]={}
        for seed in parent['rl_seeds']:
            folder=root/'rl'/role/f's{seed}'
            files={k:input_record(folder/k) for k in ('last.pt','protocol.json','summary.json','policy.pt')}
            summary=read_json(folder/'summary.json')
            assert summary['complete'] and summary['step']==parent['rl_steps']
            jobs[arm][str(seed)]=files
            inputs.extend(files.values())
    body=dict(source=str(source),jobs=jobs,smoke=smoke,episode=987,seeds=parent['rl_seeds'],
        start=parent['rl_steps'],target=12 if smoke else 50000,interval=parent['rl_interval'],
        eval_seed=parent['rl_reset'],eval_count=parent['eval_episodes'],
        confirm_seed=76000,confirm_count=2 if smoke else 12,
        simulator='One fresh reset at the continuation boundary for both arms; old checkpoints omit simulator state.',
        inputs=inputs,code_hashes=code_hashes())
    body['signature']=digest(body)
    output.mkdir(parents=True,exist_ok=True)
    path=output/'plan.json'
    if path.exists() and read_json(path)!=body:
        raise ValueError('An incompatible continuation plan already exists')
    write_json(path,body)
    return body


def train(output,arm,seed,resume=False,stop_after=None):
    plan=plan_at(output)
    assert seed in plan['seeds']
    source=Path(plan['source'])
    root,role=origin(source,arm,plan['smoke'])
    cfg,receipt,expert,roles,protocol=original.prepare(root,role,seed,plan['smoke'])
    records=plan['jobs'][arm][str(seed)]
    parent=read_json(records['protocol.json']['path'])
    summary=read_json(records['summary.json']['path'])
    assert digest(parent)==digest(protocol) and summary['signature']==parent['signature']
    assert summary['roles']==protocol['roles']
    assert protocol['native']['protocol']['train']['episode_ids']==[987]
    assert protocol['native']['protocol']['train']['transitions']==1000
    assert protocol['native']['protocol']['config']['holdout'] is None
    verify_inputs(receipt['inputs'])
    folder=output/'jobs'/arm/f's{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    last=folder/'last.pt'
    if last.exists() and not resume:
        raise FileExistsError('Use --resume to continue the existing extension')
    signature=digest(dict(plan=plan['signature'],arm=arm,seed=seed,parent=parent['signature']))
    shared.seed_all(seed+707)
    learner=DecoupledLearner(*roles,original.bc.engine.learner_config(cfg))
    for k,v in dict(initial_actor_digest=module_digest(learner.actor),initial_critic_digest=module_digest(learner.critic),
                    reference_digest=learner.reference_digest,reward_digest=learner.initial_reward_digest).items():
        assert summary[k]==v
    spec=receipt['spec']
    replay=Replay(int(cfg.rl.replay_capacity),spec['obs_dim'],len(spec['action_low']),seed+2001)
    rng=np.random.default_rng(seed+2002)
    saved=torch.load(last if last.exists() else records['last.pt']['path'],map_location='cpu',weights_only=False)
    if last.exists():
        assert saved['signature']==signature
    else:
        assert saved['signature']==parent['signature'] and saved['step']==plan['start']
        assert saved['rows']==summary['rows'] and saved['resumes']==summary['resumes']
    learner.load_state_dict(saved['learner'])
    replay.load_state_dict(saved['replay'])
    rng.bit_generator.state=saved['rng']
    shared.restore_rng(saved['global_rng'])
    step,rows=saved['step'],saved['rows']
    resets=saved.get('extension_resets',[])
    initial=dict(step=plan['start'],updates=summary['updates'],replay_size=plan['start'],
                 parent_signature=parent['signature'])
    assert replay.size==step and learner.updates==step-int(cfg.rl.learn_after)+1
    assert set(replay.arrays)==set(Replay.FIELDS)
    limit=plan['target'] if stop_after is None else stop_after
    if not step<=limit<=plan['target'] or (limit-plan['start'])%plan['interval']:
        raise ValueError('Stop point must be a declared continuation checkpoint')
    write_json(folder/'protocol.json',dict(plan=plan['signature'],signature=signature,arm=arm,seed=seed,
        initial=initial,source=records,roles=protocol['roles'],native=protocol['native']))
    if step==limit:
        return
    env=make_bc_env(cfg)
    reset_seed=seed+300000+step
    resets=[*resets,dict(step=step,seed=reset_seed)]
    shared.event(folder,'resume',step=step,updates=learner.updates,replay_size=replay.size,env_seed=reset_seed)
    try:
        obs,_=env.reset(seed=reset_seed)
        while step<limit:
            with torch.no_grad():
                action=learner.actor.sample(torch.as_tensor(obs,dtype=torch.float32)[None])[0][0].numpy()
            next_obs,_,terminated,truncated,_=env.step(action)
            replay.add(obs,action,next_obs,terminated,truncated)
            step+=1
            obs=env.reset()[0] if terminated or truncated else next_obs
            metrics=None
            for _ in range(int(cfg.rl.updates_per_step)):
                batch=mixed_batch(replay,expert['tensors'],int(cfg.rl.batch_size),float(cfg.rl.demo_fraction),rng,cfg.device)
                idx=torch.as_tensor(rng.integers(len(expert['dataset']),size=int(cfg.train.batch)))
                metrics=learner.update(batch,shared.subset(expert['tensors'],idx))
            if step%1000==0:
                shared.event(folder,'train',step=step,updates=learner.updates,critic_loss=metrics['critic_loss'])
            if (step-plan['start'])%plan['interval']:
                continue
            with shared.preserved_rng():
                rows.append(dict(step=step,**{mode:rollout(cfg,learner.actor,mode=='stochastic',plan['eval_seed'],
                    plan['eval_count']) for mode in ('deterministic','stochastic')}))
            learner.verify_frozen()
            assert learner.updates==step-int(cfg.rl.learn_after)+1
            assert replay.size==step
            shared.torch_write(last,dict(signature=signature,learner=learner.state_dict(),
                replay=replay.state_dict(),rng=rng.bit_generator.state,global_rng=shared.rng_state(),
                step=step,rows=rows,extension_resets=resets))
            policy=folder/f'policy_u{step}.pt'
            shared.torch_write(policy,dict(actor=learner.actor.state_dict(),
                actor_architecture=learner.actor.architecture_settings(),actor_observation=learner.actor.observation_settings(),
                step=step,spec=spec,roles=protocol['roles']))
            write_json(folder/'summary.json',dict(signature=signature,complete=step==plan['target'],
                step=step,updates=learner.updates,replay_size=replay.size,replay_fields=list(replay.arrays),
                reference_digest=learner.reference_digest,reward_digest=learner.initial_reward_digest,
                reference_unchanged=True,reward_unchanged=True,rows=rows,extension_resets=resets))
            shared.event(folder,'eval',step=step,det=rows[-1]['deterministic']['return_mean'],
                sto=rows[-1]['stochastic']['return_mean'],forward=rows[-1]['stochastic']['forward_mean'],
                early=rows[-1]['stochastic']['fall_by_50'])
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('init','train'))
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--arm',choices=ARMS)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--stop-after',type=int)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.command=='init':
        print(initialize(args.source.resolve(),args.output.resolve(),args.smoke)['signature'],flush=True)
    else:
        train(args.output.resolve(),args.arm,args.seed,args.resume,args.stop_after)


if __name__=='__main__':
    main()
