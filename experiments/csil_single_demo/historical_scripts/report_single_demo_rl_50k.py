"""Verify resumed checkpoints and compare 30k and 50k on identical fresh resets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
from PIL import Image
import torch

import continue_single_demo_reward_rl as runner
import run_single_demo_bc_ablation as bc
from analyze_single_demo_csil import csv_write, figure
from csil_reference.models import build_actor
from reward_benchmark.common import digest, input_record, read_json, verify_inputs, write_json
from wrappers.fixed_bc_wrapper import module_digest

LABELS = {'bc4000':'BC 4,000 reward','bc400':'BC 400 reward'}
MODES = ('deterministic','stochastic')
METRICS = ('return_mean','forward_mean','length_mean','fall_by_50','healthy_full')


def check_jobs(output,plan):
    jobs={}
    for arm in runner.ARMS:
        for seed in plan['seeds']:
            root=output/'jobs'/arm/f's{seed}'
            origin=plan['jobs'][arm][str(seed)]
            parent=read_json(origin['protocol.json']['path'])
            prior=read_json(origin['summary.json']['path'])
            protocol=read_json(root/'protocol.json')
            summary=read_json(root/'summary.json')
            signature=digest(dict(plan=plan['signature'],arm=arm,seed=seed,parent=parent['signature']))
            assert protocol['signature']==summary['signature']==signature
            assert protocol['source']==origin and protocol['roles']==parent['roles']
            assert protocol['native']==parent['native']
            assert protocol['native']['protocol']['train']['episode_ids']==[987]
            assert protocol['native']['protocol']['train']['transitions']==1000
            assert protocol['native']['protocol']['config']['holdout'] is None
            assert summary['complete'] and summary['step']==plan['target']
            assert summary['reference_unchanged'] and summary['reward_unchanged']
            assert summary['reward_digest']==prior['reward_digest']
            assert summary['reference_digest']==prior['reference_digest']
            assert summary['replay_size']==plan['target']
            assert set(summary['replay_fields'])==set(runner.Replay.FIELDS)
            assert summary['updates']-prior['updates']==plan['target']-plan['start']
            assert summary['rows'][:len(prior['rows'])]==prior['rows']
            assert [r['step'] for r in summary['rows'][len(prior['rows']):]]==list(
                range(plan['start']+plan['interval'],plan['target']+1,plan['interval']))
            assert summary['extension_resets'][0]==dict(step=plan['start'],seed=seed+300000+plan['start'])
            saved=torch.load(root/'last.pt',map_location='cpu',weights_only=False)
            assert saved['signature']==signature and saved['rows']==summary['rows']
            assert saved['step']==plan['target'] and saved['replay']['size']==plan['target']
            assert saved['learner']['updates']==summary['updates'] and saved['extension_resets']==summary['extension_resets']
            assert saved['learner']['initial_reward_digest']==prior['reward_digest']
            assert set(saved['replay']['arrays'])==set(runner.Replay.FIELDS)
            for name in ('actor_optimizer','critic_optimizer'):
                assert saved['learner'][name]['state']
            start=Path(origin['policy.pt']['path'])
            finish=root/f'policy_u{plan["target"]}.pt'
            exported=torch.load(finish,map_location='cpu',weights_only=True)
            assert exported['step']==plan['target'] and exported['roles']==protocol['roles']
            assert all(torch.equal(v,saved['learner']['actor'][k]) for k,v in exported['actor'].items())
            # Verify the saved frozen reward itself, along with its reported fingerprint.
            _,_,reward=bc.engine.load_checkpoint(protocol['roles']['reward']['path'])
            reward.load_state_dict(saved['learner']['reward'],strict=True)
            assert module_digest(reward)==prior['reward_digest']
            checkpoints={plan['start']:input_record(start)}
            for step in range(plan['start']+plan['interval'],plan['target']+1,plan['interval']):
                checkpoints[step]=input_record(root/f'policy_u{step}.pt')
            jobs[arm,seed]=dict(protocol=protocol,summary=summary,checkpoints=checkpoints)
    for seed in plan['seeds']:
        first,second=(jobs[arm,seed]['protocol'] for arm in runner.ARMS)
        assert first['native']==second['native']
        assert first['roles']['initial_actor']==second['roles']['initial_actor']
        assert first['roles']['kl_reference']==second['roles']['kl_reference']
        assert first['roles']['reward']!=second['roles']['reward']
    return jobs


def confirm(output,plan,jobs):
    parent=bc.read_plan(Path(plan['source']))
    cfg=bc.config(parent,0)
    raw=output/'confirmation'
    raw.mkdir(exist_ok=True)
    tasks=[(arm,seed,step,record) for (arm,seed),job in jobs.items() for step,record in job['checkpoints'].items()]
    source=input_record(__file__)

    def evaluate(task):
        arm,seed,step,record=task
        identity=dict(source=source,checkpoint=record,reset=plan['confirm_seed'],episodes=plan['confirm_count'])
        file=raw/f'{arm}_s{seed}_u{step}_{digest(identity)[:10]}.json'
        verify_inputs([record])
        if file.exists():
            row=read_json(file)
            assert row['identity']==identity
            return row
        policy=torch.load(record['path'],map_location='cpu',weights_only=True)
        assert policy['step']==step and policy['roles']==jobs[arm,seed]['protocol']['roles']
        actor=build_actor(policy['actor_architecture'],policy['actor_observation'],policy['actor']).eval()
        scores={m:bc.rollout(cfg,actor,m=='stochastic',plan['confirm_seed'],plan['confirm_count']) for m in MODES}
        row=dict(arm=arm,seed=seed,step=step,identity=identity,**scores)
        write_json(file,row)
        return row

    with ThreadPoolExecutor(max_workers=3) as executor:
        rows=list(executor.map(evaluate,tasks))
    for row in rows:
        for mode in MODES:
            m=row[mode]
            e=m['episodes']
            assert [r['seed'] for r in e]==list(range(plan['confirm_seed'],plan['confirm_seed']+plan['confirm_count']))
            for key,v in {'return_mean':[r['true_return'] for r in e],'forward_mean':[r['forward'] for r in e],
                          'length_mean':[r['length'] for r in e],'fall_by_50':[r['terminated'] and r['length']<=50 for r in e],
                          'healthy_full':[r['length']==1000 and not r['terminated'] for r in e]}.items():
                np.testing.assert_allclose(m[key],np.mean(v))
    return rows


def plots(output,plan,jobs):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    panels=(('deterministic','return_mean','Deterministic true return'),
        ('stochastic','return_mean','Stochastic true return'),('stochastic','forward_mean','Stochastic forward reward'),
        ('stochastic','length_mean','Stochastic episode length'),('stochastic','fall_by_50','Termination within 50 steps'),
        ('stochastic','healthy_full','Healthy full episodes'))
    data=[]
    for color,arm in zip(('#0072B2','#D55E00'),runner.ARMS):
        runs=[jobs[arm,seed]['summary']['rows'] for seed in plan['seeds']]
        steps=[r['step'] for r in runs[0]]
        for ax,(mode,key,title) in zip(axes.flat,panels):
            values=np.array([[r[mode][key] for r in seq] for seq in runs])
            mean=values.mean(0)
            sd=values.std(0,ddof=1) if len(values)>1 else np.zeros_like(mean)
            ax.plot(steps,mean,marker='o',ms=4,color=color,label=LABELS[arm])
            lower,upper=mean-sd,mean+sd
            if key in ('fall_by_50','healthy_full'):
                ax.set_ylim(-.025,1.025)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
                lower,upper=np.maximum(0,lower),np.minimum(1,upper)
            ax.fill_between(steps,lower,upper,alpha=.13,color=color)
            ax.set(title=title,xlabel='Online environment steps')
            if not plan['smoke']:
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v/1000:g}k' if v else '0'))
            data.extend(dict(arm=arm,step=step,mode=mode,metric=key,mean=float(m),seed_sd=float(s))
                        for step,m,s in zip(steps,mean,sd))
    for ax in axes.flat:
        ax.axvline(plan['start'],ls='--',color='#666666',lw=1)
        ax.grid(alpha=.18)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Single expert episode 987  ·  Mean ± 1 SD across RL seeds',fontsize=14)
    figure(fig,output,'rl_50k_learning_curves')
    csv_write(output/'learning_curves.csv',data)
    fig,axes=plt.subplots(2,3,figsize=(12.5,6.1),constrained_layout=True)
    for arm,ax_row in zip(runner.ARMS,axes):
        for ax,key,title in zip(ax_row,('return_mean','forward_mean','length_mean'),
                ('Stochastic true return','Forward reward','Episode length')):
            for color,seed in zip(('#0072B2','#D55E00','#009E73'),plan['seeds']):
                seq=jobs[arm,seed]['summary']['rows']
                seq=[r for r in seq if r['step']>=plan['start']-2*plan['interval']]
                ax.plot([r['step'] for r in seq],[r['stochastic'][key] for r in seq],
                        marker='o',ms=4,color=color,label=f'Seed {seed}')
            ax.axvline(plan['start'],ls='--',color='#666666',lw=1)
            ax.set(title=title,xlabel='Online environment steps')
            if not plan['smoke']:
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v/1000:g}k'))
            ax.grid(alpha=.18)
        ax_row[0].set_ylabel(LABELS[arm])
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Continuation outcomes by paired RL seed',fontsize=14)
    figure(fig,output,'rl_50k_by_seed')


def report(output):
    plan=runner.plan_at(output)
    jobs=check_jobs(output,plan)
    rows=confirm(output,plan,jobs)
    by_group={}
    endpoint=[]
    for arm in runner.ARMS:
        for step in range(plan['start'],plan['target']+1,plan['interval']):
            group=[r for r in rows if (r['arm'],r['step'])==(arm,step)]
            assert [r['seed'] for r in group]==plan['seeds']
            by_group[arm,step]={}
            for mode in MODES:
                scores=[r[mode] for r in group]
                stats={key:float(np.mean([m[key] for m in scores])) for key in METRICS}
                stats['seed_sd']=float(np.std([m['return_mean'] for m in scores],ddof=1)) if len(scores)>1 else 0.
                by_group[arm,step][mode]=stats
                endpoint.extend(dict(arm=arm,step=step,seed=r['seed'],mode=mode,**{k:r[mode][k] for k in METRICS})
                                for r in group)
    plots(output,plan,jobs)
    csv_write(output/'endpoints_by_seed.csv',endpoint)
    per_seed=[]
    for (arm,seed),job in jobs.items():
        for row in job['summary']['rows']:
            for mode in MODES:
                per_seed.append(dict(arm=arm,seed=seed,step=row['step'],mode=mode,
                    **{k:row[mode][k] for k in METRICS}))
    csv_write(output/'learning_curves_by_seed.csv',per_seed)
    payload=dict(plan=plan['signature'],rows=rows,table=[dict(arm=a,step=s,**x) for (a,s),x in by_group.items()])
    write_json(output/'confirmation.json',payload)
    table_rows=[]
    for (arm,step),v in by_group.items():
        d,s=(v[m] for m in MODES)
        table_rows.append(f'| {LABELS[arm]} | {step:,} | {d["return_mean"]:.1f} | {s["return_mean"]:.1f} ± {s["seed_sd"]:.1f} | '
            f'{s["forward_mean"]:.1f} | {s["length_mean"]:.1f} | {s["fall_by_50"]:.1%} | {s["healthy_full"]:.1%} |')
    paired=[]
    gains={}
    for arm in runner.ARMS:
        gains[arm]=[]
        for seed in plan['seeds']:
            a,b=(next(r['stochastic'] for r in rows if (r['arm'],r['seed'],r['step'])==(arm,seed,step))
                 for step in (plan['start'],plan['target']))
            paired.append(f'| {LABELS[arm]} | {seed} | {a["return_mean"]:.1f} | {b["return_mean"]:.1f} | '
                f'{b["return_mean"]-a["return_mean"]:+.1f} | {a["forward_mean"]:.1f} → {b["forward_mean"]:.1f} | '
                f'{a["length_mean"]:.1f} → {b["length_mean"]:.1f} |')
            gains[arm].append(b['return_mean']-a['return_mean'])
    interpretation=[]
    for arm in runner.ARMS:
        a,b=(by_group[arm,step]['stochastic'] for step in (plan['start'],plan['target']))
        pass_count=sum(delta>0 for delta in gains[arm])
        interpretation.append(f'- **{LABELS[arm]}** 的随机总回报变化 {b["return_mean"]-a["return_mean"]:+.1f}，'
            f'{pass_count}/{len(gains[arm])} 个配对 seed 提升。前进分变化 {b["forward_mean"]-a["forward_mean"]:+.1f}，'
            f'平均回合长度变化 {b["length_mean"]-a["length_mean"]:+.1f} 步。')
    total=len(jobs)*(plan['target']-plan['start'])
    resets=max(len(job['summary']['extension_resets']) for job in jobs.values())
    (output/'REPORT.zh-CN.md').write_text(
        f'# 单条专家轨迹冻结奖励长训\n\n'
        f'{len(jobs)} 个任务从 {plan["start"]:,} 续到 {plan["target"]:,} 环境步，共新增 {total:,} 步。'
        '训练只用 Hopper-v5 的 episode 987，1000 条专家转移。各 seed 从各自旧 checkpoint 恢复 '
        'actor、critic、target、Adam、经验回放和训练随机数状态。'
        f'旧 checkpoint 未保存 MuJoCo 状态，两个奖励组在续训边界用相同 seed 重新 reset。'
        f'每个任务的最大续训重置次数为 {resets}。所有训练超参和固定奖励继承各自原任务。\n\n'
        '## 共同初态复评\n\n'
        f'把续训前、各续训快照和终点模型放在同一批 {plan["confirm_count"]} 个新初态上复评。'
        '确定性使用均值动作，随机使用策略采样。回报是未折扣环境总分。早摔指 50 步内触发健康终止，'
        '跑满指完成 1000 步且未健康终止。± 为训练 seed 间的样本标准差。\n\n'
        '| 奖励来源 | RL 环境步 | 确定性回报 | 随机回报 | 随机前进分 | 随机回合长度 | 随机早摔 | 随机跑满 |\n'
        '|---|---:|---:|---:|---:|---:|---:|---:|\n'+'\n'.join(table_rows)+
        '\n\n| 奖励来源 | seed | 续训前随机回报 | 续训后随机回报 | 回报差 | 前进分 | 长度 |\n'
        '|---|---:|---:|---:|---:|---:|---:|\n'+'\n'.join(paired)+
        '\n\n'+'\n'.join(interpretation)+
        '\n\n图中沿用原训练评估初态，虚线是续训开始点。表中的新初态结果用于确认。\n\n'
        '![冻结奖励长训曲线](rl_50k_learning_curves.png)\n\n'
        '![逐 seed 曲线](rl_50k_by_seed.png)\n\n'
        '运行核对覆盖旧 checkpoint 哈希、配置与专家来源、回放字段和大小、优化步数、冻结奖励与 KL 参考，'
        '以及续训前的评估记录。\n',encoding='utf-8')
    names=['REPORT.zh-CN.md','learning_curves.csv','learning_curves_by_seed.csv',
           'endpoints_by_seed.csv','confirmation.json']
    if (output/'regression.log').exists():
        names.append('regression.log')
    for name in ('rl_50k_learning_curves','rl_50k_by_seed'):
        with Image.open(output/f'{name}.png') as image:
            image.verify()
        names.extend(f'{name}.{ext}' for ext in ('png','svg','pdf'))
    outputs=[input_record(output/n) for n in names]
    verify_inputs(outputs)
    write_json(output/'verification.json',dict(verified=True,plan=plan['signature'],jobs=len(jobs),added_steps=total,
        source=input_record(__file__),confirmation_episodes=len(rows)*2*plan['confirm_count'],outputs=outputs))
    print(payload['table'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=runner.OUTPUT)
    args=parser.parse_args()
    torch.set_num_threads(1)
    report(args.output.resolve())
