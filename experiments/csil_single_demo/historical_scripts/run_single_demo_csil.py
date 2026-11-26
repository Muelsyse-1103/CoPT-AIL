"""Two-stage single-demonstration CSIL ablation using the existing learner."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get('COPT_REPO', 'E:/RL/RLHF/CoPT-AIL')).resolve()
sys.path.insert(0, str(REPO))

import numpy as np
from omegaconf import OmegaConf
import torch

from csil_reference import experiment as engine
from reward_benchmark.common import digest, input_record, read_json, verify_inputs, write_json

DEFAULT = HERE / 'single_demo_csil_20261113'
BC = REPO / 'artifacts/csil_clean_demo_probe_20261104/jobs/clean_d1/s0/bc_u4000.pt'
EXPERT = REPO / 'experts/Hopper-v5.npz'
ARMS = {'beta001': .01, 'beta003': .03, 'beta010': .1}
SEEDS = (0, 1, 2)
SELECTION = 'Highest mean stochastic true return at step 20000, then lowest stochastic fall-by-50, then closest to beta_ratio 0.03'


def init(output, smoke=False):
    state, _, _ = engine.load_checkpoint(BC)
    train = state['pretraining']['provenance']
    with np.load(EXPERT, allow_pickle=False) as archive:
        assert np.unique(archive['episode_id']).tolist() == [987] and len(archive['obs']) == 1000
    assert train['episode_ids'] == [987] and train['transitions'] == 1000
    assert train['sha256'] == input_record(EXPERT)['sha256']
    plan = dict(format='csil-single-demo-ablation-v1', source=input_record(__file__),
                checkpoint=input_record(BC), expert=input_record(EXPERT),
                protected={p: input_record(REPO / p)['sha256'] for p in engine.SOURCES},
                episode=987, transitions=1000, actor_lr=.0001, arms=ARMS,
                seeds=[0] if smoke else list(SEEDS), steps=8 if smoke else 20000,
                pretrain=2 if smoke else 5000, eval_every=4 if smoke else 2500,
                eval_seed=51000, eval_episodes=1 if smoke else 10,
                confirm_seed=61000, smoke=smoke, selection=SELECTION)
    plan['signature'] = digest(plan)
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'plan.json'
    if path.exists() and read_json(path) != plan:
        raise ValueError('Output already contains another signed plan')
    write_json(path, plan)
    return plan


def read_plan(output):
    plan = read_json(output / 'plan.json')
    verify_inputs([plan[k] for k in ('source', 'checkpoint', 'expert')])
    if {p: input_record(REPO / p)['sha256'] for p in engine.SOURCES} != plan['protected']:
        raise RuntimeError('Protected sources changed')
    assert digest({k: v for k, v in plan.items() if k != 'signature'}) == plan['signature']
    return plan


def configuration(plan, beta, seed, refine):
    state, _, _ = engine.load_checkpoint(plan['checkpoint']['path'])
    cfg = OmegaConf.create(state['config'])
    cfg.device, cfg.torch_threads, cfg.seed = 'cpu', 1, seed
    cfg.expert.path, cfg.expert.demos, cfg.expert.seed = plan['expert']['path'], 1, 0
    cfg.holdout = None
    cfg.rl.beta_ratio, cfg.rl.actor_lr = beta, plan['actor_lr']
    cfg.rl.steps, cfg.rl.critic_pretrain, cfg.rl.refine_reward = plan['steps'], plan['pretrain'], refine
    cfg.rl.checkpoint_update = 4000
    cfg.rl.checkpoint_every = plan['eval_every']
    cfg.eval.interval, cfg.eval.seed, cfg.eval.episodes = plan['eval_every'], plan['eval_seed'], plan['eval_episodes']
    if plan['smoke']:
        cfg.rl.batch_size, cfg.train.batch, cfg.rl.learn_after, cfg.rl.critic_hidden_dim = 16, 16, 1, 16
        cfg.rl.replay_capacity, cfg.rl.freeze_check_every = 64, 1
    return cfg


def job_dir(output, arm, seed):
    return output / 'jobs' / arm / f's{seed}'


def train(output, arm, seed, resume=False):
    plan = read_plan(output)
    if seed not in plan['seeds']:
        raise ValueError('Seed is outside the signed plan')
    refine = arm == 'refine'
    if refine:
        winner = read_json(output / 'temperature_selection.json')
        if winner['plan_signature'] != plan['signature']:
            raise ValueError('Selection plan mismatch')
        verify_inputs(winner['inputs'])
        beta = winner['beta_ratio']
    else:
        beta = plan['arms'][arm]
    prepared = engine.prepare(configuration(plan, beta, seed, refine))
    assert prepared[2]['provenance']['episode_ids'] == [987] and len(prepared[2]['dataset']) == 1000
    directory = job_dir(output, arm, seed)
    existing = directory / 'last.pt'
    if resume and existing.exists():
        saved = torch.load(existing, map_location='cpu', weights_only=False)
        if saved['step'] == plan['steps']:
            return verify_job(output, plan, arm, seed)
    engine.train_rl(prepared, plan['checkpoint']['path'], directory, resume=resume)
    return verify_job(output, plan, arm, seed)


def mode_stats(row):
    eps = row['episodes']
    return dict(return_mean=row['mean_return'], length_mean=row['mean_length'],
                fall_by_50=float(np.mean([e['terminated'] and e['length'] <= 50 for e in eps])),
                healthy_full=float(np.mean([e['length'] == 1000 and not e['terminated'] for e in eps])))


def verify_job(output, plan, arm, seed):
    directory = job_dir(output, arm, seed)
    summary = read_json(directory / 'summary.json')
    protocol = read_json(directory / 'protocol.json')
    native = protocol['protocol']
    actual_config = native['config']
    refine = arm == 'refine'
    beta = read_json(output / 'temperature_selection.json')['beta_ratio'] if refine else plan['arms'][arm]
    want_cfg = OmegaConf.to_container(configuration(plan, beta, seed, refine), resolve=True)
    for key in ('output_dir', 'resume', 'checkpoint'):
        want_cfg.pop(key, None)
    assert actual_config == want_cfg
    assert native['train']['episode_ids'] == [987] and native['train']['transitions'] == 1000
    assert native['train']['sha256'] == plan['expert']['sha256']
    assert native['sources'] == plan['protected']
    assert protocol['checkpoint_sha256'] == plan['checkpoint']['sha256']
    assert summary['reference_unchanged'] and summary['fixed_reward'] == (not refine)
    changed = summary['initial_reward_digest'] != summary['final_reward_digest']
    assert changed == refine
    assert abs(protocol['initialization']['initial_kl']) < 1e-5
    rows = summary['rows']
    assert [r['step'] for r in rows] == list(range(0, plan['steps'] + 1, plan['eval_every']))
    assert summary['updates'] == (plan['steps'] - actual_config['rl']['learn_after'] + 1) * actual_config['rl']['updates_per_step']
    state = torch.load(directory / 'last.pt', map_location='cpu', weights_only=False)
    expected = hashlib.sha256((protocol['signature'] + plan['checkpoint']['sha256']).encode()).hexdigest()
    assert state['signature'] == expected and state['step'] == plan['steps'] and state['resumes'] == 0
    assert state['learner']['updates'] == summary['updates']
    assert set(state['replay']['arrays']) == {'obs', 'actions', 'next_obs', 'terminated', 'truncated'}
    assert bool(state['learner']['reward_optimizer']) == refine
    result = dict(arm=arm, seed=seed, beta_ratio=beta, episode=987, steps=plan['steps'],
                  actor_lr=actual_config['rl']['actor_lr'], reward_updated=changed,
                  deterministic=mode_stats(rows[-1]), stochastic=mode_stats(rows[-1]['stochastic']),
                  start_deterministic=mode_stats(rows[0]),
                  inputs=[input_record(directory / f) for f in ('summary.json', 'protocol.json', 'policy.pt', 'reward.pt')])
    write_json(directory / 'verified.json', result)
    return result


def group_stats(jobs):
    return {mode: {k: float(np.mean([job[mode][k] for job in jobs])) for k in
                   ('return_mean', 'length_mean', 'fall_by_50', 'healthy_full')} |
                  {'seed_sd': float(np.std([job[mode]['return_mean'] for job in jobs], ddof=1)) if len(jobs)>1 else None}
            for mode in ('deterministic', 'stochastic')}


def select(output):
    plan = read_plan(output)
    matrix = {arm: [verify_job(output, plan, arm, seed) for seed in plan['seeds']] for arm in plan['arms']}
    groups = {arm: group_stats(jobs) for arm, jobs in matrix.items()}
    chosen = max(groups, key=lambda arm: (groups[arm]['stochastic']['return_mean'],
                 -groups[arm]['stochastic']['fall_by_50'], -abs(plan['arms'][arm]-.03)))
    result = dict(plan_signature=plan['signature'], chosen=chosen, beta_ratio=plan['arms'][chosen],
                  selection=plan['selection'], groups=groups, jobs=matrix,
                  inputs=[item for jobs in matrix.values() for job in jobs for item in job['inputs']])
    path = output / 'temperature_selection.json'
    if path.exists() and read_json(path) != result:
        raise ValueError('Temperature choice was already locked for different results')
    write_json(path, result)
    return {k: v for k, v in result.items() if k not in ('jobs','inputs')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('init', 'train', 'select'))
    p.add_argument('--output', type=Path, default=DEFAULT)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--arm', choices=(*ARMS, 'refine'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.command == 'init':
        result = init(a.output.resolve(), a.smoke)
    elif a.command == 'select':
        result = select(a.output.resolve())
    else:
        if not a.arm:
            p.error('train needs --arm')
        result = train(a.output.resolve(), a.arm, a.seed, a.resume)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
