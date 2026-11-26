"""Paired single-trajectory BC training and checkpoint export."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

import run_single_demo_csil as previous
from csil_reference import experiment as engine
from csil_reference.models import build_actor
from module.coherent import CoherentReward
from reward_benchmark.common import digest, input_record, read_json, verify_inputs, write_json
from scripts import csil_experiment as shared
from wrappers.fixed_bc_wrapper import make_bc_env

HERE = Path(__file__).resolve().parent
REPO = previous.REPO
DEFAULT = HERE / 'single_demo_bc_ablation_20261114'
HOLDOUT = REPO / 'experts/bc_demo_count_20261028/Hopper-v5_holdout10.npz'
POOL = REPO / 'artifacts/reward_benchmark_20261109_validation/pool'
ARMS = {'plain': 0., 'l2_1e4': .0001, 'l2_1e3': .001}
STEPS = [400, 800, 1200, 1600, 2500, 4000, 8000, 12000]


def initialize(output, smoke=False):
    state, _, _ = engine.load_checkpoint(previous.BC)
    with np.load(previous.EXPERT, allow_pickle=False) as z:
        assert len(z['obs']) == 1000 and np.unique(z['episode_id']).tolist() == [987]
    with np.load(HOLDOUT, allow_pickle=False) as z:
        assert 987 not in z['episode_id']
    expert = input_record(previous.EXPERT)
    assert state['pretraining']['provenance']['episode_ids'] == [987]
    assert state['pretraining']['provenance']['sha256'] == expert['sha256']
    plan = dict(format='single-demo-bc-ablation-v1', smoke=smoke, episode=987, transitions=1000,
        source=input_record(__file__), expert=expert, holdout=input_record(HOLDOUT),
        anchor=input_record(previous.BC), pool=[input_record(POOL/f) for f in ('manifest.json','trajectories.npz')],
        sources={p:input_record(REPO/p)['sha256'] for p in engine.SOURCES},
        bc_seeds=[0] if smoke else [0,1,2], arms=ARMS, snapshots=[4,8] if smoke else STEPS,
        eval_episodes=2 if smoke else 8, dev_reset=71000, confirm_reset=72000,
        std_factors=[.7,1.,1.4], rl_seeds=[0] if smoke else [0,1,2],
        rl_steps=8 if smoke else 30000, rl_interval=4 if smoke else 5000, rl_reset=73000, rl_confirm_reset=74000,
        l2='0.5 * lambda * sum of squared matrix weights, excluding covariance and biases',
        selection='BC checkpoint per arm: mean stochastic return, then early fall, then earlier snapshot. '
            'Reward finalist: dev equal-length local trajectory preference, retaining near-state action preference and usable stochastic BC.')
    plan['signature'] = digest(plan)
    output.mkdir(parents=True, exist_ok=True)
    path = output/'plan.json'
    if path.exists() and read_json(path) != plan:
        raise ValueError('Existing BC protocol differs')
    write_json(path, plan)
    return plan


def read_plan(output):
    plan = read_json(output/'plan.json')
    assert digest({k:v for k,v in plan.items() if k!='signature'}) == plan['signature']
    verify_inputs([plan[k] for k in ('source','expert','holdout','anchor')]+plan['pool'])
    assert {p:input_record(REPO/p)['sha256'] for p in engine.SOURCES} == plan['sources']
    return plan


def config(plan, seed):
    state, _, _ = engine.load_checkpoint(plan['anchor']['path'])
    cfg = OmegaConf.create(state['config'])
    cfg.device, cfg.torch_threads, cfg.seed = 'cpu', 1, seed
    cfg.expert.path, cfg.expert.demos, cfg.expert.seed = plan['expert']['path'], 1, 0
    cfg.holdout = plan['holdout']['path']
    cfg.bc.updates, cfg.bc.snapshots = plan['snapshots'][-1], plan['snapshots']
    cfg.rl.checkpoint_update = plan['snapshots'][0]
    cfg.eval.seed, cfg.eval.episodes = plan['dev_reset'], plan['eval_episodes']
    return cfg


@torch.inference_mode()
def rollout(cfg, actor, stochastic, seed, count):
    """Vectorize actor inference while preserving distinct MuJoCo episodes and noise."""
    envs = [make_bc_env(cfg) for _ in range(count)]
    generators = [torch.Generator().manual_seed(seed+100000+i) for i in range(count)]
    rows = [dict(seed=seed+i, true_return=0., length=0, forward=0., survive=0.,
                 terminated=False, truncated=False, startup_return=0.) for i in range(count)]
    try:
        obs = np.stack([env.reset(seed=seed+i)[0] for i,env in enumerate(envs)]).astype(np.float32)
        active = list(range(count))
        while active:
            x = torch.from_numpy(obs[active])
            mean, log_std = actor.params(x)
            if stochastic:
                noise = torch.stack([torch.randn(actor.settings.action_dim, generator=generators[i]) for i in active])
                action = (mean + log_std.exp()*noise).tanh().numpy()
            else:
                action = mean.tanh().numpy()
            following = []
            for j, i in enumerate(active):
                obs[i], reward, term, trunc, info = envs[i].step(action[j])
                row = rows[i]
                row['length'] += 1
                row['true_return'] += float(reward)
                row['forward'] += float(info.get('reward_forward',0.))
                row['survive'] += float(info.get('reward_survive',0.))
                if row['length'] <= 50:
                    row['startup_return'] += float(reward)
                row['terminated'], row['truncated'] = bool(term), bool(trunc)
                if not (term or trunc):
                    following.append(i)
            active = following
    finally:
        for env in envs:
            env.close()
    return dict(episodes=rows,
        return_mean=float(np.mean([r['true_return'] for r in rows])),
        fall_by_50=float(np.mean([r['terminated'] and r['length']<=50 for r in rows])),
        healthy_full=float(np.mean([r['length']==1000 and not r['terminated'] for r in rows])),
        forward_mean=float(np.mean([r['forward'] for r in rows])),
        length_mean=float(np.mean([r['length'] for r in rows])))


def diagnostics(cfg, actor, train, holdout, seed, count, modes=('deterministic','stochastic')):
    actor.eval()
    return dict(train=shared.density_metrics(actor, train['tensors']),
        holdout=shared.density_metrics(actor, holdout['tensors']),
        **{mode:rollout(cfg,actor,mode=='stochastic',seed,count) for mode in modes})


def checkpoint(directory, step):
    return directory/f'bc_u{step}.pt'


def train(output, arm, seed, resume=False):
    plan = read_plan(output)
    if arm not in plan['arms'] or seed not in plan['bc_seeds']:
        raise ValueError('Unknown BC arm or seed')
    cfg, spec, data, holdout, observation, settings, native = engine.prepare(config(plan, seed))
    assert data['provenance']['episode_ids'] == [987] and len(data['dataset']) == 1000
    assert data['provenance']['sha256'] == plan['expert']['sha256']
    directory = output/'bc'/arm/f's{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    last = directory/'last.pt'
    if last.exists() and not resume:
        raise FileExistsError('Use --resume for the same BC job')
    protocol = dict(plan=plan['signature'], arm=arm, seed=seed, l2=plan['arms'][arm], native=native)
    signature = digest(protocol)
    write_json(directory/'protocol.json', protocol)
    shared.seed_all(seed)
    actor = build_actor(asdict(settings), observation)
    penalty_weights = [p for name,p in actor.named_parameters() if p.ndim>=2 and name!='cholesky_raw']
    assert penalty_weights and not any(p is actor.cholesky_raw for p in penalty_weights)
    optimizer = torch.optim.Adam(actor.parameters(), lr=float(cfg.bc.learning_rate), betas=tuple(cfg.agent.actor_betas))
    assert cfg.bc.sampler=='replacement' and cfg.agent.max_grad_norm is None
    sampler = engine.ReplacementBatches(len(data['dataset']), int(cfg.train.batch), seed)
    step, rows = 0, []
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=True)
        assert saved['signature'] == signature
        actor.load_state_dict(saved['actor'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler'])
        step, rows = saved['step'], saved['rows']
        verify_inputs([r['checkpoint'] for r in rows])
    for budget in plan['snapshots']:
        if budget <= step:
            continue
        actor.train()
        while step < budget:
            b = shared.subset(data['tensors'], sampler.next())
            loss, _ = actor.supervised_loss(b['obs'], b['actions'])
            if protocol['l2']:
                loss = loss + .5*protocol['l2']*sum(p.square().sum() for p in penalty_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite BC loss at {step}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
        assert all(torch.isfinite(p).all() for p in actor.parameters())
        metrics = diagnostics(cfg, actor, data, holdout, plan['dev_reset'], plan['eval_episodes'])
        path = checkpoint(directory, step)
        shared.torch_write(path, engine.export_checkpoint(actor, cfg, spec, data['provenance'], step, budget))
        rows.append(dict(arm=arm,seed=seed,step=step,checkpoint=input_record(path),**metrics))
        shared.torch_write(last, dict(signature=signature, actor=actor.state_dict(), optimizer=optimizer.state_dict(),
            sampler=sampler.state_dict(), step=step, rows=rows))
        write_json(directory/'summary.json', dict(signature=signature, complete=step==plan['snapshots'][-1], rows=rows))
        print(arm, seed, step, 'det', round(metrics['deterministic']['return_mean'],2),
            'sto',round(metrics['stochastic']['return_mean'],2),'holdout NLL',round(metrics['holdout']['nll'],3),flush=True)
    return rows


def calibrated(path, factor, export=None):
    state, actor, _ = engine.load_checkpoint(path)
    cfg = OmegaConf.create(state['config'])
    settings = asdict(actor.settings)
    settings['prior_variance'] *= factor**2
    cfg.csil.prior_variance = settings['prior_variance']
    scaled = build_actor(settings, state['actor_observation'], state['actor']).eval()
    with torch.inference_mode():
        x = torch.stack((actor.observation_mean, actor.observation_mean+actor.observation_std))
        original_mean, original_std = actor.params(x)
        mean, std = scaled.params(x)
        assert torch.equal(original_mean,mean)
        torch.testing.assert_close(std-original_std, torch.full_like(std, np.log(factor)), atol=1e-6, rtol=1e-6)
    if export is not None:
        data = state['pretraining']
        shared.torch_write(export,engine.export_checkpoint(scaled,cfg,state['spec'],data['provenance'],data['updates'],data['budget']))
        engine.load_checkpoint(export)
    return state, scaled, CoherentReward(scaled, cfg.reward.prior, cfg.reward.per_action_dim)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('init','train'))
    parser.add_argument('--output',type=Path,default=DEFAULT)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--arm',choices=ARMS)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.command=='init':
        print(initialize(args.output.resolve(),args.smoke)['signature'])
    else:
        train(args.output.resolve(),args.arm,args.seed,args.resume)
