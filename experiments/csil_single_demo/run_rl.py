"""Portable entry for the episode-987 reward-only BC2750/BC4000 RL comparison."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
from omegaconf import OmegaConf
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ['COPT_REPO'] = str(ROOT)
sys.path.insert(0, str(Path(__file__).parent / 'historical_scripts'))

from run_single_demo_bc_ablation import rollout
from agent.coherent import Replay, mixed_batch
from csil_reference import experiment as engine
from reward_benchmark.common import digest, input_record, read_json, write_json
from reward_benchmark.learner import DecoupledLearner
from scripts import csil_experiment as shared
from scripts.audit_bc_action_branches import restore, snapshot
from wrappers.fixed_bc_wrapper import make_bc_env


def run(args):
    torch.set_num_threads(1)
    cfg = OmegaConf.load(Path(__file__).parent / 'recipe.json')
    cfg.expert.path = str(ROOT / cfg.expert.path)
    cfg.seed = args.seed
    target, every = args.steps, 5000
    if args.smoke:
        cfg.rl.critic_pretrain, cfg.rl.learn_after = 2, 1
        target, every = 10, 5
    prepared = engine.prepare(cfg)
    cfg, spec, train = prepared[:3]
    assets = Path(__file__).parent / 'checkpoints'
    reference_file, reward_file = assets / 'bc4000.pt', assets / f'{args.reward}.pt'
    _, reference, _ = engine.load_checkpoint(reference_file)
    state, _, reward = engine.load_checkpoint(reward_file)
    recorded = state['pretraining']['provenance']
    assert recorded['sha256'] == train['provenance']['sha256']
    assert recorded['episode_ids'] == train['provenance']['episode_ids'] == [987]
    assert state['spec'] == spec
    protocol = dict(script=input_record(__file__), reference=input_record(reference_file), reward=input_record(reward_file),
                    expert=input_record(cfg.expert.path), seed=args.seed, steps=target, interval=every, smoke=args.smoke)
    signature = digest(protocol)
    folder = args.output.resolve() / args.reward / f's{args.seed}'
    folder.mkdir(parents=True, exist_ok=True)
    last = folder / 'last.pt'
    if any(folder.iterdir()) and not (args.resume and last.is_file()):
        raise FileExistsError(f'Use --resume for {folder}')
    shared.seed_all(args.seed + 707)
    learner = DecoupledLearner(reference, reference, reward, engine.learner_config(cfg))
    shared.seed_all(args.seed + 909)
    replay = Replay(int(cfg.rl.replay_capacity), spec['obs_dim'], len(spec['action_low']), args.seed + 2001)
    rng = np.random.default_rng(args.seed + 2002)
    tensors, step, rows = train['tensors'], 0, []
    saved = None
    if last.is_file():
        saved = torch.load(last, weights_only=False, map_location='cpu')
        assert saved['signature'] == signature
        learner.load_state_dict(saved['learner'])
        replay.load_state_dict(saved['replay'])
        rng.bit_generator.state = saved['data_rng']
        shared.restore_rng(saved['global_rng'])
        step, rows = saved['step'], saved['rows']
    else:
        examples = {k:v.clone() for k,v in tensors.items()}
        unknown = ~examples['next_action_known']
        with torch.no_grad():
            examples['next_actions'][unknown] = reference.deterministic(examples['next_obs'][unknown])
        for _ in range(int(cfg.rl.critic_pretrain)):
            idx = torch.as_tensor(rng.integers(len(examples['obs']), size=int(cfg.train.batch)))
            learner.pretrain_step(shared.subset(examples, idx))
        learner.finish_pretraining()
    write_json(folder / 'protocol.json', protocol)
    env = make_bc_env(cfg)
    try:
        obs, _ = env.reset(seed=300000 + args.seed)
        if saved is not None:
            obs = restore(env.env, saved['simulator'])
            del saved

        def save():
            with shared.preserved_rng():
                count = 2 if args.smoke else 12
                rows.append(dict(step=step, **{mode:rollout(cfg,learner.actor,mode=='stochastic',76000,count)
                                               for mode in ('deterministic','stochastic')}))
            learner.verify_frozen()
            shared.torch_write(last, dict(signature=signature, learner=learner.state_dict(), replay=replay.state_dict(),
                data_rng=rng.bit_generator.state, global_rng=shared.rng_state(), simulator=snapshot(env.env),step=step,rows=rows))
            write_json(folder / 'summary.json', dict(step=step, complete=step==target, rows=rows))
            print(args.reward,args.seed,step,rows[-1]['stochastic']['return_mean'],flush=True)
        if not rows:
            save()
        while step < target:
            with torch.no_grad():
                action=learner.actor.sample(torch.as_tensor(obs,dtype=torch.float32)[None])[0][0].numpy()
            nxt, _, terminated, truncated, _ = env.step(action)
            replay.add(obs,action,nxt,terminated,truncated)
            step += 1
            obs=env.reset()[0] if terminated or truncated else nxt
            if step >= cfg.rl.learn_after:
                batch=mixed_batch(replay,tensors,int(cfg.rl.batch_size),float(cfg.rl.demo_fraction),rng,cfg.device)
                idx=torch.as_tensor(rng.integers(len(train['dataset']),size=int(cfg.train.batch)))
                learner.update(batch,shared.subset(tensors,idx))
            if step==30000:
                obs,_=env.reset(seed=330000+args.seed)
            if step%every==0 or step==target:
                save()
    finally:
        env.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reward',choices=('bc2750','bc4000'),default='bc2750')
    parser.add_argument('--seed',type=int,choices=(0,1,2),default=0)
    parser.add_argument('--steps',type=int,default=60000)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/csil_single_demo')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if not 1<=args.steps<=100000:
        parser.error('steps must be in [1,100000] for the recorded replay capacity')
    run(args)
