"""Analyze single-demonstration CSIL ablations and a shared reward audit pool."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial import cKDTree
import torch

import run_single_demo_csil as run
from csil_reference.models import build_actor
from reward_benchmark.common import digest, input_record, read_json, verify_inputs, write_json
from reward_benchmark.metrics import pair_metrics
from reward_benchmark.pool import load_pool, rollout
from reward_benchmark.scoring import discounted
from reward400_trace import capture, restore
from wrappers.fixed_bc_wrapper import make_bc_env

COLORS = ['#0072B2', '#D55E00', '#009E73']
BASE_POOL = run.REPO / 'artifacts/reward_benchmark_20261109_validation/pool'
AUDIT_SEEDS = (61000, 61001, 61002)


def csv_write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure(fig, output, name):
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(output / f'{name}.{ext}', dpi=165, facecolor='white')
    plt.close(fig)


def evaluator_identity():
    import inspect
    return dict(function_sha256=digest(inspect.getsource(confirmation)),
                simulator_evaluator=input_record(run.engine.__file__))


def get_policy(directory):
    state = torch.load(directory / 'policy.pt', map_location='cpu', weights_only=True)
    return build_actor(state['actor_architecture'], state['actor_observation'], state['actor']).eval(), state['spec']


def confirmation(output, plan, arms):
    cfg = run.configuration(plan, .03, 0, False)
    cfg.eval.seed, cfg.eval.episodes = plan['confirm_seed'], 10
    _, start, initial_reward = run.engine.load_checkpoint(plan['checkpoint']['path'])
    report = output / 'audit'
    report.mkdir(exist_ok=True)
    entries = [('bc', None, plan['checkpoint']['path'], None)] + [
        (arm, seed, run.job_dir(output, arm, seed) / 'policy.pt', run.job_dir(output, arm, seed) / 'reward.pt')
        for arm in arms for seed in plan['seeds']]

    def evaluate(entry):
        arm, seed, path, reward_path = entry
        inputs = [input_record(path)] + ([input_record(reward_path)] if reward_path else [])
        identity = dict(inputs=inputs, seed=cfg.eval.seed, episodes=cfg.eval.episodes, evaluator=evaluator_identity())
        file = report / f'confirm_{arm}_s{seed}_{digest(identity)[:10]}.json'
        if file.exists():
            cached = read_json(file)
            if cached['identity'] != identity:
                raise ValueError('Confirmation cache inputs changed')
            return cached
        if arm == 'bc':
            actor, reward = start, initial_reward
        else:
            actor, _ = get_policy(Path(path).parent)
            _, _, reward = run.engine.load_checkpoint(reward_path)
        rows = {mode: run.engine.evaluate(cfg, actor, reward, mode == 'stochastic')
                for mode in ('deterministic', 'stochastic')}
        item = dict(arm=arm, seed=seed, identity=identity, episodes=rows,
                    **{mode: run.mode_stats(row) for mode, row in rows.items()})
        write_json(file, item)
        return item

    with ThreadPoolExecutor(max_workers=4) as workers:
        return list(workers.map(evaluate, entries))


def common_pool(output, plan, winner):
    report = output / 'audit'
    report.mkdir(exist_ok=True)
    roles = [(arm, seed, run.job_dir(output, arm, seed))
             for arm in (winner, 'refine') for seed in plan['seeds']]
    provenance = dict(plan=plan['signature'], seeds=AUDIT_SEEDS,
        old_pool=[input_record(BASE_POOL / f) for f in ('manifest.json', 'trajectories.npz')],
        policies=[input_record(d / 'policy.pt') for _, _, d in roles], source=input_record(__file__))
    key = digest(provenance)
    path = report / 'common_pool.npz'
    metadata = report / 'common_pool.json'
    if metadata.exists():
        saved = read_json(metadata)
        if saved['signature'] != key:
            raise ValueError('Common pool provenance changed')
        verify_inputs([saved['arrays']])
        with np.load(path, allow_pickle=False) as archive:
            return saved, {k: archive[k] for k in archive.files}

    manifest, original = load_pool(BASE_POOL)
    rows, parts = [], []
    keys = ('obs', 'actions', 'true_rewards')
    for i, row in enumerate(manifest['rows']):
        if row['split'] == 'dev' and row.get('episode_id') != plan['episode']:
            start, end = original['offsets'][i:i+2]
            rows.append(dict(source='old_dev', uid=row['uid'], family=row['family'], cluster=row['cluster'], length=int(end-start)))
            parts.append({k: original[k][start:end] for k in keys})
    cfg = run.configuration(plan, .03, 0, False)

    def generate(role):
        arm, seed, directory = role
        actor, spec = get_policy(directory)
        result = []
        for reset in AUDIT_SEEDS:
            for mode in ('deterministic', 'stochastic'):
                arrays, _ = rollout(cfg, spec, actor, mode, reset)
                row = dict(source='paired_endpoint', uid=f'{arm}/s{seed}/{reset}/{mode}', family=f'{arm}/{mode}',
                           cluster=f'endpoint_reset:{reset}', length=len(arrays['obs']))
                result.append((row, {k: arrays[k] for k in keys}))
        return result

    with ThreadPoolExecutor(max_workers=4) as workers:
        for result in workers.map(generate, roles):
            for row, arrays in result:
                rows.append(row)
                parts.append(arrays)
    combined = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    combined['offsets'] = np.array([0] + list(np.cumsum([r['length'] for r in rows])), dtype=np.int64)
    np.savez_compressed(path, **combined)
    saved = dict(signature=key, provenance=provenance, arrays=input_record(path), rows=rows)
    write_json(metadata, saved)
    return saved, combined


def coverage_sets(plan, pool, arrays, actor):
    with np.load(plan['expert']['path'], allow_pickle=False) as z:
        obs = z['obs'].astype(np.float32)
        actions = z['actions'].astype(np.float32)
    assert len(obs) == 1000 and np.max(np.abs(actions)) <= 1.000001
    mu, sd = actor.observation_mean.numpy(), actor.observation_std.numpy()
    standardized = (obs - mu) / sd
    scale = np.sqrt(obs.shape[1])
    # A temporal block holdout provides a distance scale with only one trajectory.
    distances = []
    ticks = np.arange(len(obs))
    for left in range(0, len(obs), 100):
        test = (ticks >= left) & (ticks < left+100)
        rest = (ticks < left-25) | (ticks >= left+125)
        distances.extend(cKDTree(standardized[rest]).query(standardized[test])[0]/scale)
    threshold = float(np.quantile(distances, .95))
    valid = np.concatenate([np.arange(a, b) for a, b, row in zip(arrays['offsets'][:-1], arrays['offsets'][1:], pool['rows'])
                            if row['source'] == 'paired_endpoint'])
    d = cKDTree(standardized).query((arrays['obs'][valid]-mu)/sd)[0]/scale
    rng = np.random.default_rng(781)
    far = valid[d > threshold]
    selected = rng.choice(far, min(512, len(far)), replace=False) if len(far) else np.array([],dtype=int)
    far_stratum = 'above_expert_block_p95'
    if not len(selected):
        # Relative distance remains descriptive when the expert-calibrated set is empty.
        cutoff = float(np.quantile(d,.95))
        fallback = valid[d>=cutoff]
        selected = rng.choice(fallback,min(512,len(fallback)),replace=False)
        far_stratum = 'exploratory_most_distant_5pct_of_online_pool'
    near = np.linspace(0, len(obs)-1, 256, dtype=int)
    common_actions = rng.uniform(-1., 1., (128, actions.shape[1])).astype(np.float32)
    # Local negatives perturb recorded expert actions using the same unit-action offsets.
    perturbations = rng.normal(0., .15, (len(near), 16, actions.shape[1])).astype(np.float32)
    negative = np.clip(actions[near, None, :] + perturbations, -1., 1.)
    selected_distance = cKDTree(standardized).query((arrays['obs'][selected]-mu)/sd)[0]/scale if len(selected) else []
    return dict(expert_obs=obs[near], expert_actions=actions[near], negative=negative,
        online_obs=arrays['obs'][selected], online_indices=selected, online_distance=selected_distance,
        all_online_indices=valid, all_online_distances=d,
        uniform_actions=common_actions, threshold=threshold, online_count=len(valid), far_count=len(far), far_stratum=far_stratum)


@torch.inference_mode()
def score(reward, obs, actions):
    return np.concatenate([reward(torch.from_numpy(o), torch.from_numpy(a)).reshape(-1).numpy().astype(float)
                           for o,a in zip(np.array_split(obs, max(1,(len(obs)+511)//512)),
                                          np.array_split(actions, max(1,(len(actions)+511)//512)))])


@torch.inference_mode()
def action_scores(reward, obs, actions):
    if not len(obs):
        return np.empty((0, actions.shape[-2]))
    if actions.ndim == 2:
        actions = np.broadcast_to(actions, (len(obs), *actions.shape))
    return score(reward, np.repeat(obs, actions.shape[1], axis=0),
                 actions.reshape(-1, actions.shape[-1]).copy()).reshape(len(obs), actions.shape[1])


@torch.inference_mode()
def local_branches(output, plan, pool, arrays, coverage):
    """Shared same-state perturbations with a real finite-horizon return difference."""
    near = coverage['all_online_indices'][coverage['all_online_distances'] <= coverage['threshold']]
    candidates = {}
    for row, begin, end in zip(pool['rows'], arrays['offsets'][:-1], arrays['offsets'][1:]):
        if row['source'] != 'paired_endpoint':
            continue
        indices = near[(near >= begin) & (near < end)]
        if not len(indices):
            continue
        arm, seed, reset, mode = row['uid'].split('/')
        offset = int(indices[(3 * (len(indices)-1)) // 4] - begin)
        candidates.setdefault((arm, int(seed[1:])), []).append((int(reset), mode, int(begin), offset))
    cfg = run.configuration(plan, .03, 0, False)
    anchors, observations, actions, offsets = [], [], [], [0]
    env = make_bc_env(cfg)
    try:
        for (arm, seed), entries in candidates.items():
            actor, _ = get_policy(run.job_dir(output, arm, seed))
            for i in np.linspace(0, len(entries)-1, min(4, len(entries)), dtype=int):
                reset, mode, begin, offset = entries[i]
                obs, _ = env.reset(seed=reset)
                for action in arrays['actions'][begin:begin+offset]:
                    obs, _, terminated, truncated, _ = env.step(action)
                    assert not (terminated or truncated)
                np.testing.assert_array_equal(np.asarray(obs, dtype=np.float32), arrays['obs'][begin+offset])
                saved = capture(env, obs)
                key = 830000 + len(anchors)*31
                delta = np.random.default_rng(key).standard_normal(actor.settings.action_dim).astype(np.float32)
                delta *= .25 / np.linalg.norm(delta)
                alternatives = []
                for sign in (0, -1, 1):
                    repeats = []
                    for repeat in range(2):
                        obs = restore(env, saved)
                        noise = torch.Generator().manual_seed(key+repeat)
                        obs_seq, action_seq, rewards = [], [], []
                        for t in range(50):
                            x = torch.as_tensor(obs, dtype=torch.float32)[None]
                            z = torch.randn((1, actor.settings.action_dim), generator=noise)
                            action = actor.sample(x, z)[0][0].numpy()
                            if t < 5:
                                action = np.clip(action + sign*delta, -1., 1.)
                            obs_seq.append(x[0].numpy().copy())
                            action_seq.append(action.copy())
                            obs, value, terminated, truncated, _ = env.step(action)
                            rewards.append(float(value))
                            if terminated or truncated:
                                break
                        observations.append(np.stack(obs_seq))
                        actions.append(np.stack(action_seq))
                        offsets.append(offsets[-1]+len(rewards))
                        repeats.append(dict(index=len(offsets)-2, true_discounted=discounted(rewards,.99)))
                    alternatives.append(dict(sign=sign, repeats=repeats))
                anchors.append(dict(arm=arm, seed=seed, reset=reset, source_mode=mode, offset=offset,
                                    alternatives=alternatives))
    finally:
        env.close()
    data = dict(obs=np.concatenate(observations) if observations else np.empty((0, arrays['obs'].shape[1]), np.float32),
                actions=np.concatenate(actions) if actions else np.empty((0, arrays['actions'].shape[1]), np.float32),
                offsets=np.asarray(offsets))
    path = output/'audit/local_branches.npz'
    np.savez_compressed(path, **data)
    write_json(output/'audit/local_branches.json', dict(pool_signature=pool['signature'], arrays=input_record(path),
        perturb_steps=5, perturb_l2=.25, horizon=50, repeats=2, min_true_gap=2., anchors=anchors))
    return anchors, data


def local_metrics(reward, anchors, branches):
    if not anchors:
        return dict(local_anchors=0, local_pairs=0, local_agreement=None, local_regret=None)
    values = score(reward, branches['obs'], branches['actions'])
    returns = [discounted(values[a:b],.99) for a,b in zip(branches['offsets'][:-1],branches['offsets'][1:])]
    credits, regret = [], []
    for anchor in anchors:
        true, learned = [], []
        for alt in anchor['alternatives']:
            true.append(np.mean([r['true_discounted'] for r in alt['repeats']]))
            learned.append(np.mean([returns[r['index']] for r in alt['repeats']]))
        for i,j in itertools.combinations(range(len(true)),2):
            gap = true[i]-true[j]
            if abs(gap)>2:
                predicted = learned[i]-learned[j]
                credits.append(.5 if abs(predicted)<=1e-8 else float(gap*predicted>0))
        regret.append(max(true)-true[int(np.argmax(learned))])
    return dict(local_anchors=len(anchors), local_pairs=len(credits),
                local_agreement=float(np.mean(credits)) if credits else None, local_regret=float(np.mean(regret)))


def probe_metrics(reward, data):
    far = action_scores(reward, data['online_obs'], data['uniform_actions'])
    expert = score(reward, data['expert_obs'], data['expert_actions'])
    negative = action_scores(reward, data['expert_obs'], data['negative'])
    margin = expert[:, None] - negative
    return dict(
        far_abs_p95=float(np.quantile(np.abs(far), .95)),
        far_positive_p99=float(np.quantile(far, .99)),
        far_negative_p01=float(np.quantile(far, .01)),
        far_within_state_p95_p05=float(np.median(np.quantile(far, .95, axis=1) - np.quantile(far, .05, axis=1))),
        near_expert_margin=float(np.mean(margin)),
        near_expert_win=float(np.mean((margin > 1e-8) + .5 * (np.abs(margin) <= 1e-8))),
    )


def reward_drift(output, plan, data, anchors, branches, rows):
    archived = sorted((output/'audit/refinement_reward_checkpoints').glob('s*_u*.pt'))
    if not archived:
        return []
    names = ('far_abs_p95', 'far_positive_p99', 'far_negative_p01', 'far_within_state_p95_p05',
             'near_expert_margin', 'near_expert_win', 'local_agreement', 'local_regret')
    timeline = []
    for row in rows:
        refined = row['arm'] == 'refine'
        timeline.append(dict(seed=row['seed'], step=plan['steps'] if refined else 0,
            checkpoint=row['reward'] if refined else plan['checkpoint'], **{k:row[k] for k in names}))
    for path in archived:
        seed_text, step_text = path.stem.split('_')
        seed, step = int(seed_text[1:]), int(step_text[1:])
        state, _, reward = run.engine.load_checkpoint(path)
        assert seed in plan['seeds'] and 0 < step < plan['steps']
        assert state['training_stage'] == 'refined_reward' and state['rl_steps'] == step
        assert state['bc_source_sha256'] == plan['checkpoint']['sha256']
        assert state['pretraining']['provenance']['episode_ids'] == [987]
        local = local_metrics(reward, anchors, branches)
        timeline.append(dict(seed=seed, step=step, checkpoint=input_record(path),
            **probe_metrics(reward, data), **{k:local[k] for k in ('local_agreement', 'local_regret')}))
    return sorted(timeline, key=lambda r:(r['seed'], r['step']))


def reward_audit(output, plan, winner):
    pool, arrays = common_pool(output, plan, winner)
    _, actor, _ = run.engine.load_checkpoint(plan['checkpoint']['path'])
    data = coverage_sets(plan, pool, arrays, actor)
    np.savez_compressed(output/'audit/reward_probes.npz', **{k:v for k,v in data.items() if isinstance(v,np.ndarray)})
    anchors, branches = local_branches(output, plan, pool, arrays, data)
    true = [float(arrays['true_rewards'][a:b].sum()) for a,b in zip(arrays['offsets'][:-1],arrays['offsets'][1:])]
    groups = [r['cluster'] for r in pool['rows']]
    families = [r['family'] for r in pool['rows']]
    rows = []
    for arm in (winner, 'refine'):
        for seed in plan['seeds']:
            path = run.job_dir(output, arm, seed)/'reward.pt'
            state, _, reward = run.engine.load_checkpoint(path)
            assert state['pretraining']['provenance']['episode_ids'] == [987]
            values = score(reward, arrays['obs'], arrays['actions'])
            predicted = [discounted(values[a:b], .99) for a,b in zip(arrays['offsets'][:-1],arrays['offsets'][1:])]
            overall = pair_metrics(true, predicted, groups, families, 5., bootstrap=0)
            hard = pair_metrics(true, predicted, groups, families, 5., 200., bootstrap=0)
            rows.append(dict(arm=arm, seed=seed, reward=input_record(path),
                **probe_metrics(reward, data),
                ranking=overall['agreement'], hard_ranking=hard['agreement'], pairs=overall['pairs'], hard_pairs=hard['pairs'],
                **local_metrics(reward, anchors, branches)))
    return dict(pool_signature=pool['signature'], trajectories=len(pool['rows']), threshold=data['threshold'],
        online_states=data['online_count'], low_coverage_states=data['far_count'], probed_far=len(data['online_obs']),
        far_stratum=data['far_stratum'], expert_states=len(data['expert_obs']), uniform_actions=128, perturbations=16,
        explanation='Single demonstration block holdout distance p95, 100-step blocks with 25-step temporal buffers. '
            'Same sampled low-coverage states, uniform actions and recorded expert/perturbed actions for all reward models.',
        rows=rows, reward_drift=reward_drift(output, plan, data, anchors, branches, rows))


def plots(output, plan, winner, audit):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    names = {arm: f'β/α = {beta:g}' for arm,beta in plan['arms'].items()}
    names['refine'] = 'Online refinement'
    datasets = []
    for filename, arms in [('temperature_curves', list(plan['arms'])), ('refinement_curves', [winner,'refine'])]:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), constrained_layout=True)
        for arm,color in zip(arms,COLORS):
            runs = [read_json(run.job_dir(output,arm,seed)/'summary.json')['rows'] for seed in plan['seeds']]
            for ax, mode, key, title in zip(axes, ('deterministic','stochastic','stochastic'),
                    ('return_mean','return_mean','fall_by_50'), ('Deterministic true return','Stochastic true return','Stochastic termination by 50 steps')):
                series = [{r['step']:run.mode_stats(r if mode=='deterministic' else r['stochastic'])[key]
                           for r in trace if mode=='deterministic' or 'stochastic' in r} for trace in runs]
                steps = sorted(set.intersection(*(set(s) for s in series)))
                values = np.array([[s[step] for step in steps] for s in series])
                mean = values.mean(0)
                sd = values.std(0,ddof=1) if len(values)>1 else np.zeros_like(mean)
                label = 'Frozen reward' if filename == 'refinement_curves' and arm == winner else names[arm]
                ax.plot(steps,mean,color=color,marker='o',ms=4,label=label)
                ax.fill_between(steps, np.maximum(0,mean-sd) if key=='fall_by_50' else mean-sd,
                    np.minimum(1,mean+sd) if key=='fall_by_50' else mean+sd,color=color,alpha=.13)
                ax.set(title=title,xlabel='Environment steps')
                ax.grid(alpha=.2)
                if key=='fall_by_50':ax.set_ylim(-.025,1.025);ax.yaxis.set_major_formatter(PercentFormatter(1))
                for step,m,s in zip(steps,mean,sd):
                    datasets.append(dict(figure=filename,arm=arm,step=step,mode=mode,metric=key,mean=float(m),seed_sd=float(s)))
        axes[0].legend(fontsize=9)
        fig.suptitle(('Fixed temperature sweep' if filename=='temperature_curves' else f'Frozen vs online refinement at β/α = {plan["arms"][winner]:g}')+
                     '\nOne expert episode (987)  ·  Means and ±1 SD across RL seeds',fontsize=13)
        figure(fig,output,filename)
    csv_write(output/'learning_curves.csv', datasets)
    fig,axes = plt.subplots(2,2,figsize=(10,6.8),constrained_layout=True)
    for ax,key,title,unit in zip(axes.flat,('far_abs_p95','near_expert_margin','local_agreement','ranking'),
        ('Low coverage: absolute reward P95','Expert states: action margin',
         'Covered states: action-segment agreement','Trajectory-pool agreement'),
        ('Raw learned reward','Expert minus perturbed (raw)','Agreement','Agreement')):
        for seed in plan['seeds']:
            vals=[r[key] for r in audit['rows'] if r['seed']==seed]
            if all(v is not None for v in vals):ax.plot([0,1],vals,marker='o',alpha=.75,label=f'Seed {seed}')
        ax.set(xticks=[0,1],xticklabels=['Frozen','Refined'],title=title,ylabel=unit)
        ax.grid(alpha=.2)
        if key in ('local_agreement', 'ranking'):
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(0,1)
    axes[0,0].legend(fontsize=9)
    fig.suptitle('Reward audit on identical states and actions',fontsize=13)
    figure(fig,output,'reward_audit')
    if audit['reward_drift']:
        timeline = audit['reward_drift']
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), constrained_layout=True)
        for ax, key, title in zip(axes.flat,
                ('far_abs_p95','far_within_state_p95_p05','near_expert_margin','local_agreement'),
                ('Low coverage: absolute reward P95','Low coverage: within-state P95−P05',
                 'Expert action minus perturbed','Covered states: action-segment agreement')):
            if timeline[0][key] is not None:
                ax.axhline(timeline[0][key], color='#666666', ls='--', lw=1, label='Frozen reward')
            for seed,color in zip(plan['seeds'],COLORS):
                series = [r for r in timeline if r['seed'] == seed]
                ax.plot([r['step'] for r in series], [r[key] for r in series], color=color,
                        marker='o', ms=4, label=f'Seed {seed}')
            ax.set(title=title, xlabel='Environment steps', ylabel='Agreement' if key=='local_agreement' else 'Raw learned reward')
            if key=='local_agreement':
                ax.set_ylim(0,1)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=9)
        fig.suptitle('Reward refinement on fixed state and action probes',fontsize=13)
        figure(fig,output,'reward_drift')
        csv_write(output/'reward_drift.csv',[{k:v for k,v in r.items() if k!='checkpoint'} for r in timeline])


def analyze(output):
    plan = run.read_plan(output)
    selection = read_json(output/'temperature_selection.json')
    assert selection['plan_signature'] == plan['signature']
    verify_inputs(selection['inputs'])
    winner = selection['chosen']
    tuned = [run.verify_job(output,plan,'refine',s) for s in plan['seeds']]
    refined = run.group_stats(tuned)
    rows = confirmation(output,plan,[*plan['arms'],'refine'])
    confirmation_groups = {arm:run.group_stats([r for r in rows if r['arm']==arm]) for arm in ('bc',*plan['arms'],'refine')}
    confirmation_winner = max(plan['arms'], key=lambda arm: (confirmation_groups[arm]['stochastic']['return_mean'],
        -confirmation_groups[arm]['stochastic']['fall_by_50']))
    audit = reward_audit(output,plan,winner)
    plots(output,plan,winner,audit)
    endpoints = []
    for split, records in [('selection',[r for jobs in selection['jobs'].values() for r in jobs]+tuned), ('confirmation',rows)]:
        for record in records:
            for mode in ('deterministic','stochastic'):
                endpoints.append(dict(split=split,arm=record['arm'],seed=record['seed'],mode=mode,**record[mode]))
    csv_write(output/'endpoint_metrics.csv',endpoints)
    csv_write(output/'reward_audit.csv',[{k:v for k,v in r.items() if k!='reward'} for r in audit['rows']])
    paired = []
    for seed in plan['seeds']:
        freeze = next(r for r in rows if r['arm']==winner and r['seed']==seed)
        refine = next(r for r in rows if r['arm']=='refine' and r['seed']==seed)
        for mode in ('deterministic','stochastic'):
            a,b = freeze[mode],refine[mode]
            paired.append(dict(seed=seed,mode=mode,frozen_return=a['return_mean'],refined_return=b['return_mean'],
                return_delta=b['return_mean']-a['return_mean'],frozen_fall_by_50=a['fall_by_50'],refined_fall_by_50=b['fall_by_50']))
    csv_write(output/'paired_confirmation.csv',paired)
    tail = {}
    for arm in (*plan['arms'],'refine'):
        curves = [read_json(run.job_dir(output, arm, seed)/'summary.json')['rows'] for seed in plan['seeds']]
        count = min(3, len(curves[0])-1)
        tail[arm] = run.group_stats([
            {mode:{key:float(np.mean([run.mode_stats(row if mode=='deterministic' else row['stochastic'])[key]
                                    for row in curve[-count:]]))
                    for key in ('return_mean','length_mean','fall_by_50','healthy_full')}
             for mode in ('deterministic','stochastic')}
            for curve in curves])
    result = dict(episode=plan['episode'],transitions=plan['transitions'],seeds=plan['seeds'],steps=plan['steps'],
        selection=selection['groups'],winner=winner,beta_ratio=selection['beta_ratio'],refinement_selection=refined,
        tail_training_evaluation=tail,
        confirmation=confirmation_groups,confirmation_frozen_highest_stochastic=confirmation_winner,
        paired_confirmation=paired,audit=audit)
    write_json(output/'results.json',result)
    make_report(output,plan,result)
    figure_names = ['temperature_curves','refinement_curves','reward_audit']
    tables = ['endpoint_metrics.csv','reward_audit.csv','learning_curves.csv','paired_confirmation.csv']
    if audit['reward_drift']:
        figure_names.append('reward_drift')
        tables.append('reward_drift.csv')
    names = ['results.json', 'REPORT.zh-CN.md', *tables]
    names.extend(f'{name}.{ext}' for name in figure_names for ext in ('png', 'svg', 'pdf'))
    audit_dir = output/'audit'
    raw_names = ('common_pool.json','common_pool.npz','local_branches.json','local_branches.npz','reward_probes.npz')
    raw_outputs = [input_record(audit_dir/f) for f in raw_names]
    confirm_files = [audit_dir/f'confirm_{row["arm"]}_s{row["seed"]}_{digest(row["identity"])[:10]}.json'
                     for row in rows]
    archive_inputs = [r['checkpoint'] for r in audit['reward_drift'] if 0 < r['step'] < plan['steps']]
    write_json(output/'outputs_manifest.json',dict(analysis=input_record(__file__),
        inputs=[input_record(output/'plan.json'), input_record(output/'temperature_selection.json'),
            *selection['inputs'], *(item for job in tuned for item in job['inputs']), *archive_inputs],
        outputs=[*[input_record(output/f) for f in names], *raw_outputs,
            *(input_record(f) for f in confirm_files)]))
    return result


def make_report(output, plan, result):
    def table(groups):
        lines = ['| 设置 | 确定性真实回报 | 随机真实回报 | 随机早摔率 | 随机健康跑满率 |',
                 '|---|---:|---:|---:|---:|']
        for arm,stats in groups.items():
            d,s = (stats[m] for m in ('deterministic','stochastic'))
            display = '初始 BC' if arm=='bc' else '在线修正' if arm=='refine' else f'冻结 β/α={plan["arms"][arm]:g}'
            fmt = lambda r: f"{r['return_mean']:.1f}" + (f" ± {r['seed_sd']:.1f}" if r['seed_sd'] is not None else '')
            lines.append(f"| {display} | {fmt(d)} | {fmt(s)} | {s['fall_by_50']:.1%} | {s['healthy_full']:.1%} |")
        return '\n'.join(lines)
    winner=result['winner']; audit=result['audit']
    a,b=([r for r in audit['rows'] if r['arm']==arm] for arm in (winner,'refine'))
    frozen,refined=(result['confirmation'][arm] for arm in (winner,'refine'))
    sto=frozen['stochastic']; new_sto=refined['stochastic']
    robust=result['confirmation_frozen_highest_stochastic']
    robust_stats=result['confirmation'][robust]['stochastic']
    det_delta=refined['deterministic']['return_mean']-frozen['deterministic']['return_mean']
    supported=new_sto['return_mean']>sto['return_mean'] and new_sto['fall_by_50']<=sto['fall_by_50']
    practical=(new_sto['return_mean']>robust_stats['return_mean'] and
               new_sto['fall_by_50']<=robust_stats['fall_by_50'])
    decision='配对结果支持把在线修正作为候选。' if supported else '配对结果支持保留冻结基线。'
    recommendation=('独立复评也支持在线修正作为下一轮主候选。' if supported and practical else
                    f'下一轮优先使用冻结 β/α={plan["arms"][robust]:g} 作为基线。')
    paired_rows='\n'.join(f"| {r['seed']} | {r['mode']} | {r['frozen_return']:.1f} | {r['refined_return']:.1f} | {r['return_delta']:+.1f} |" for r in result['paired_confirmation'])
    fmt=lambda rows,key:f'{np.mean([r[key] for r in rows]):.4f}' if all(r[key] is not None for r in rows) else '无样本'
    comparisons=[('far_abs_p95','低覆盖绝对奖励 P95'),('far_positive_p99','低覆盖奖励 P99'),('far_negative_p01','低覆盖奖励 P01'),
        ('far_within_state_p95_p05','低覆盖状态内 P95−P05'),('near_expert_margin','专家动作减扰动动作奖励差'),
        ('near_expert_win','专家动作胜率'),('local_agreement','覆盖内同状态动作段排序'),('local_regret','按奖励选动作的真实回报损失'),
        ('ranking','共同轨迹总体排序'),('hard_ranking','共同轨迹难例排序')]
    audit_table='\n'.join(f'| {name} | {fmt(a,key)} | {fmt(b,key)} |' for key,name in comparisons)
    drift_text = ''
    if audit['reward_drift']:
        intermediate = sorted({r['step'] for r in audit['reward_drift']} - {0, plan['steps']})
        steps_text = '、'.join(str(step) for step in intermediate)
        drift_text = (f'\n修正过程另存了 {steps_text} 步的奖励快照。图中每个点使用同一批终点评估状态和动作。'
                      '虚线为全程固定的原奖励。\n\n![奖励修正轨迹](reward_drift.png)\n')
    (output/'REPORT.zh-CN.md').write_text(f'''# 单条专家轨迹的 CSIL 温度与奖励修正消融

训练使用 Minari Hopper-v5 专家 episode 987，1000 个 transition。BC@4000 seed0 同时提供初始 actor、KL 参考和初始奖励。SARSA 预训练与 RL 专家回放读取同一条轨迹。每组 {len(plan['seeds'])} 个 RL seed，每个 {plan['steps']} 环境步，actor 学习率 `1e-4`。固定温度组按原评估初态的终点随机真实回报均值选胜出温度，回报相同再看早摔率。胜出 `beta_ratio={result['beta_ratio']:g}`。冻结对照沿用胜出组权重，在线修正从同一个 BC 起点、按相同种子重新训练。

奖励初始化为 BC 动作概率与均匀先验的对数密度比，按 Hopper 的 3 个动作维度取均值。温度比 `beta_ratio=β/α` 控制 actor 更新的 KL 系数，参考策略始终固定为初始 BC。每次在线更新用 512 个 transition，专家和在线回放各半，折扣系数为 0.99。在线修正使用现有 CSIL 目标，将专家动作分数上推，并用在线样本的凸正则约束分数，SGD 学习率 0.001。它更新独立奖励网络。Hopper 真实奖励用于评估和诊断。

## 温度选择与奖励修正

{table(result['selection'] | {'refine':result['refinement_selection']})}

原评估初态下，最后三次评估的平均值如下。先对每个训练 seed 取这三点的均值，再按 seed 汇总。此表用于观察终点是否代表近期训练表现。

{table(result['tail_training_evaluation'])}

## 独立 reset 确认

{table(result['confirmation'])}

两列真实回报是每回合未折扣 Hopper 环境总分。确定性执行 `tanh(均值)`，随机模式采样动作。每个 seed 每种模式 10 个回合，先平均回合再平均训练 seed。阴影和 ± 为 seed 标准差。早摔定义为在 50 步内真实终止，健康跑满为 1000 步无真实终止。确认使用 61000–61009，温度选择使用 51000–51009。独立 reset 检查初态敏感性，训练种子仍是同一组。

确认初态下冻结组最高随机均值来自 `beta_ratio={plan['arms'][robust]:g}`，回报 {robust_stats['return_mean']:.1f}、早摔 {robust_stats['fall_by_50']:.1%}。温度选择阶段的胜出组仍用于奖励修正的配对比较。

{decision} 相比同温度冻结组，修正组随机真实回报变化 {new_sto['return_mean']-sto['return_mean']:+.1f}，随机早摔率从 {sto['fall_by_50']:.1%} 变为 {new_sto['fall_by_50']:.1%}，确定性真实回报变化 {det_delta:+.1f}。此处以确认初态下更高的随机回报且早摔率不增加作为迁移判断。{recommendation}

| RL seed | 模式 | 冻结回报 | 修正回报 | 修正减冻结 |
|---|---|---:|---:|---:|
{paired_rows}

![固定温度学习曲线](temperature_curves.png)

![冻结与修正学习曲线](refinement_curves.png)

## 专家覆盖内外的奖励

共同池有 {audit['trajectories']} 条轨迹，由原开发池和两个策略组在相同初态采样的终点轨迹组成，均保留原动作。开发专家和这些在线轨迹用于诊断。阈值 {audit['threshold']:.4f} 来自单条训练轨迹按 100 步分块留出、前后 25 步缓冲的标准化最近邻距离 P95。共同在线池 {audit['online_states']} 个状态中有 {audit['low_coverage_states']} 个超过阈值。主要审计使用超过阈值的状态。如果这个集合为空，改用在线池距离最高的 5% 作为探索性远状态对照。实际使用 {audit['far_stratum']}，抽取 {audit['probed_far']} 个状态，逐状态对相同 128 个随机动作评分。专家侧在 256 个训练轨迹状态比较记录动作与相同 16 个扰动动作。

| 指标 | 冻结奖励 | 在线修正 |
|---|---:|---:|
{audit_table}

前三项和状态内范围描述分布外输出的绝对值和区分幅度，量纲为训练 raw 奖励。训练专家动作差衡量这一条已知轨迹上的偏好是否保留。共同轨迹排序比较真实总回报与学习奖励折扣和，差值超过 5 纳入，难例差值最多 200。比例列用 0–1 表示。

覆盖内同状态对照从 {a[0]['local_anchors']} 个在线物理状态分支，比较原策略动作与前五步加正负扰动的动作。每个选项用两组共同噪声跑 50 步，真实折扣回报差超过 2 的 {a[0]['local_pairs']} 对进入排序。真实回报损失比较奖励选中的选项和该状态下真实表现最好的选项。局部样本的起始状态来自同一批在线轨迹。

![奖励覆盖审计](reward_audit.png)
{drift_text}

此实验从一条固定演示和一个 BC 初始化出发，3 个训练 seed 反映在线训练随机性。状态距离与局部动作扰动是诊断口径，性能判断以真实回报和早摔为主。

`plan.json` 固定训练和选择口径，`temperature_selection.json` 锁定温度。`jobs/` 包含原训练协议、日志和最终模型，`audit/` 包含共同池、动作探针和确认回合。CSV、图和 `results.json` 可由 `analyze_single_demo_csil.py` 重建。
''',encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=run.DEFAULT)
    a=p.parse_args(); torch.set_num_threads(1)
    result=analyze(a.output.resolve())
    print(json.dumps({k:v for k,v in result.items() if k!='audit'},indent=2))
