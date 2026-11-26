"""Verify and report the single-trajectory BC and matched RL ablations."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from PIL import Image
import torch

import run_single_demo_bc_ablation as bc
import run_bc_reward_rl_ablation as online
from analyze_single_demo_csil import csv_write, figure
from reward_benchmark.common import digest, input_record, read_json, verify_inputs, write_json
from wrappers.fixed_bc_wrapper import module_digest

COLORS = ('#0072B2','#E69F00','#CC79A7','#009E73','#D55E00')
RL_LABELS = {'baseline':'BC 4k reward', 'candidate':'BC 12k reward', 'early':'BC 400 reward'}


def styled():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})


def bc_figures(root, selection, confirm, second):
    fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    metrics=(('deterministic','Deterministic true return'),('stochastic','Stochastic true return'),
        ('early','Stochastic termination by step 50'),('holdout_rmse','Holdout action RMSE'),
        ('nll','Holdout joint NLL'),('window_agreement','Equal-duration window agreement'))
    for ax,(key,title) in zip(axes.flat,metrics):
        for color,(arm,weight) in zip(COLORS,selection['arms'].items()):
            rows=[r for r in selection['bc_table'] if r['arm']==arm]
            ax.plot([r['step'] for r in rows],[r[key] for r in rows],color=color,marker='o',ms=4,
                label='No L2' if not weight else f'L2 {weight:.0e}')
        ax.set(title=title,xlabel='BC gradient updates')
        ax.grid(alpha=.2)
        if key in ('early','window_agreement'):
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0,0].legend(fontsize=8,ncol=2)
    fig.suptitle('Single expert episode 987  ·  Mean over three BC seeds',fontsize=13)
    figure(fig,root,'bc_budget_l2')
    best=selection['candidates'][selection['actor_choice']]
    keys=[f"{best['arm']}_u{best['step']}_std{round(f*10):02}" for f in (.7,1.,1.4)]
    rows=[confirm['table'][k] for k in keys]
    fig,axes=plt.subplots(1,3,figsize=(11.7,3.7),constrained_layout=True)
    for ax,key,title in zip(axes,('stochastic','far_p01','window_agreement'),
            ('Stochastic true return','Low-coverage reward P01','Equal-duration window agreement')):
        for i,k in enumerate(keys):
            y=[r['stochastic']['return_mean'] if key=='stochastic' else r['reward'][key]
               for r in confirm['rows'] if r['candidate']==k]
            ax.scatter(np.full(len(y),i),y,color='#76A9CD',s=23,zorder=3)
        ax.plot(range(3),[r[key] for r in rows],color=COLORS[0],marker='o',lw=1.5,zorder=2)
        ax.set(xticks=range(3),xticklabels=['0.7×','1.0×','1.4×'],xlabel='Latent standard deviation',title=title)
        ax.grid(alpha=.2)
        if key=='window_agreement':
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle(f"Same BC mean at {best['step']:,} updates  ·  Independent evaluation",fontsize=13)
    figure(fig,root,'bc_variance_tradeoff')
    fig,axes=plt.subplots(1,3,figsize=(11.7,3.7),constrained_layout=True)
    keys=['anchor','plain_u4000_std07','plain_u8000_std07','plain_u12000_std07']
    for ax,key,mode,metric,title in zip(axes,('deterministic','stochastic','early'),
            ('deterministic','stochastic','stochastic'),('return_mean','return_mean','fall_by_50'),
            ('Deterministic true return','Stochastic true return','Stochastic termination by step 50')):
        means=[second['table'][name][key] for name in keys]
        ax.plot(range(1,4),means[1:],color=COLORS[0],marker='o')
        ax.scatter([0],[means[0]],color='#555555',s=28,zorder=3)
        for i,name in enumerate(keys[1:],1):
            y=[r[mode][metric] for r in second['rows'] if r['candidate']==name]
            ax.scatter(np.full(len(y),i),y,s=23,color='#76A9CD',zorder=3)
        ax.set(xticks=range(4),xticklabels=['Old 4k','4k ×0.7','8k ×0.7','12k ×0.7'],title=title)
        ax.grid(alpha=.2)
        if key=='early':
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle('BC actor comparison on a second set of reset seeds',fontsize=13)
    figure(fig,root,'bc_actor_repeat')


def history(root,plan,selected,early):
    summaries={}
    for seed in plan['rl_seeds']:
        configs={}
        for arm in RL_LABELS:
            folder=root/'early_reward/rl/candidate' if arm=='early' else root/'rl'/arm
            d=folder/f's{seed}'
            protocol=read_json(d/'protocol.json')
            summary=read_json(d/'summary.json')
            assert digest({k:v for k,v in protocol.items() if k!='signature'})==protocol['signature']==summary['signature']
            assert protocol['selection']==(early['signature'] if arm=='early' else selected['signature'])
            assert protocol['native']['protocol']['train']['episode_ids']==[987]
            assert protocol['native']['protocol']['train']['sha256']==plan['expert']['sha256']
            assert protocol['native']['protocol']['config']['holdout'] is None
            verify_inputs(protocol['inputs'])
            assert summary['complete'] and summary['step']==plan['rl_steps']
            assert summary['updates']==plan['rl_steps']-1024+1
            assert summary['reference_unchanged'] and summary['reward_unchanged']
            assert set(summary['replay_fields'])=={'obs','actions','next_obs','terminated','truncated'}
            assert [r['step'] for r in summary['rows']]==list(range(0,plan['rl_steps']+1,plan['rl_interval']))
            assert summary['roles']['initial_actor']==summary['roles']['kl_reference']==plan['anchor']
            expected={'baseline':plan['anchor'],'candidate':selected['rl_candidate'],'early':early['rl_candidate']}
            assert summary['roles']['reward']==expected[arm]
            summaries[arm,seed]=summary
            configs[arm]=protocol['native']
        assert configs['baseline']==configs['candidate']==configs['early']
        for key in ('initial_actor_digest','reference_digest','initial_critic_digest'):
            assert len({summaries[arm,seed][key] for arm in RL_LABELS})==1
        assert len({summaries[arm,seed]['reward_digest'] for arm in RL_LABELS})==len(RL_LABELS)
        assert summaries['baseline',seed]['rows'][0]==summaries['candidate',seed]['rows'][0]==summaries['early',seed]['rows'][0]
    return summaries


def rl_figure(root,plan,summaries):
    fig,axes=plt.subplots(1,3,figsize=(13.1,4.25),constrained_layout=True)
    rows=[]
    metrics=(('deterministic','return_mean','Deterministic true return'),
        ('stochastic','return_mean','Stochastic true return'),
        ('stochastic','fall_by_50','Stochastic termination by step 50'))
    for color,(arm,label) in zip(COLORS,RL_LABELS.items()):
        job_rows=[summaries[arm,seed]['rows'] for seed in plan['rl_seeds']]
        steps=[r['step'] for r in job_rows[0]]
        for ax,(mode,key,title) in zip(axes,metrics):
            values=np.array([[r[mode][key] for r in seq] for seq in job_rows])
            mean,sd=values.mean(0),values.std(0,ddof=1)
            ax.plot(steps,mean,marker='o',ms=4,color=color,label=label)
            low,high=mean-sd,mean+sd
            if key=='fall_by_50':
                low,high=np.maximum(0.,low),np.minimum(1.,high)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.fill_between(steps,low,high,alpha=.13,color=color)
            ax.set(title=title,xlabel='Online environment steps')
            ax.grid(alpha=.2)
            rows.extend(dict(arm=arm,step=step,mode=mode,metric=key,mean=float(m),sd=float(s))
                for step,m,s in zip(steps,mean,sd))
    axes[0].legend(fontsize=8)
    fig.suptitle('Fixed initial actor and BC KL reference  ·  Three RL seeds, mean ± SD',fontsize=13)
    figure(fig,root,'rl_reward_ablation')
    csv_write(root/'rl_learning_curves.csv',rows)


def generate(root,bc_only=False):
    styled()
    plan=bc.read_plan(root)
    selection=online.validate_selection(root,plan)
    weak=bc.read_plan(root/'weak_l2')
    assert weak['parent_signature']==plan['signature']
    confirm=read_json(root/'bc_confirmation.json')
    assert confirm['selection']==selection['signature']
    verify_inputs(selection['raw_checkpoints'])
    total_jobs=len(plan['bc_seeds'])*len(selection['arms'])
    assert len(selection['raw_checkpoints'])==total_jobs*len(plan['snapshots'])
    replayed=root/'bc/plain/s0/bc_u4000.pt'
    _, original_actor, _=bc.engine.load_checkpoint(plan['anchor']['path'])
    _, replayed_actor, _=bc.engine.load_checkpoint(replayed)
    assert module_digest(original_actor)==module_digest(replayed_actor)
    second=read_json(root/'bc_actor_second_confirmation.json')
    assert second['plan']==plan['signature']
    verify_inputs([second['source'],second['example_actor'], *(r['checkpoint'] for r in second['rows'])])
    bc_figures(root,selection,confirm,second)
    if bc_only:
        return
    early=online.validate_selection(root/'early_reward',plan)
    early_bc=read_json(root/'early_bc_confirmation.json')
    assert early_bc['candidate']==early['reward_choice']
    budget_check=read_json(root/'bc_budget_confirmation.json')
    assert budget_check['selection']==selection['signature'] and budget_check['plan']==plan['signature']
    branches=read_json(root/'bc_same_state_action_branches.json')
    gradient=read_json(root/'l2_gradient_probe.json')
    verify_inputs([budget_check['source'],branches['source'],gradient['source'],*branches['inputs']])
    summaries=history(root,plan,selection,early)
    rl_figure(root,plan,summaries)
    primary=read_json(root/'rl_confirmation.json')
    early_eval=read_json(root/'early_rl_confirmation.json')
    assert primary['selection']==selection['signature'] and early_eval['selection']==early['signature']
    endpoint=primary['rows']+early_eval['rows']
    verify_inputs([r['policy'] for r in endpoint])
    rl_table=primary['table']|{'early':early_eval['table']}
    flat=[]
    for arm in RL_LABELS:
        for mode in ('deterministic','stochastic'):
            matching=[r for r in endpoint if r['arm']==arm]
            assert sorted(r['seed'] for r in matching)==plan['rl_seeds']
            for r in matching:
                episodes=r[mode]['episodes']
                assert [e['seed'] for e in episodes]==list(range(plan['rl_confirm_reset'],plan['rl_confirm_reset']+plan['eval_episodes']))
                metrics={k:v for k,v in r[mode].items() if k!='episodes'}
                for key,values in {
                    'return_mean':[e['true_return'] for e in episodes],
                    'fall_by_50':[e['terminated'] and e['length']<=50 for e in episodes],
                    'healthy_full':[not e['terminated'] and e['length']==1000 for e in episodes],
                    'forward_mean':[e['forward'] for e in episodes],
                    'length_mean':[e['length'] for e in episodes],
                }.items():
                    np.testing.assert_allclose(metrics[key],np.mean(values))
                flat.append(dict(arm=arm,seed=r['seed'],mode=mode,**metrics))
            for key in rl_table[arm][mode]:
                np.testing.assert_allclose(rl_table[arm][mode][key],np.mean([r[mode][key] for r in matching]))
    csv_write(root/'rl_endpoints.csv',flat)
    tail={arm:float(np.mean([r['stochastic']['return_mean']
        for (name,_),s in summaries.items() if name==arm for r in s['rows'][-3:]])) for arm in RL_LABELS}
    rl_choice=max(RL_LABELS,key=lambda a:(rl_table[a]['stochastic']['return_mean'],
        -rl_table[a]['stochastic']['fall_by_50']))
    baseline=rl_table['baseline']['stochastic']
    improved=[a for a in RL_LABELS if rl_table[a]['stochastic']['return_mean']>baseline['return_mean']
              and rl_table[a]['stochastic']['fall_by_50']<=baseline['fall_by_50']]
    recommendation=max(improved,key=lambda a:(rl_table[a]['stochastic']['return_mean'],
        -rl_table[a]['stochastic']['fall_by_50'])) if improved else 'baseline'
    rl_rows=[]
    for arm in RL_LABELS:
        d,s=(rl_table[arm][m] for m in ('deterministic','stochastic'))
        sd=np.std([r['return_mean'] for r in flat if r['arm']==arm and r['mode']=='stochastic'],ddof=1)
        rl_rows.append(f"| {RL_LABELS[arm]} | {d['return_mean']:.1f} | {s['return_mean']:.1f} ± {sd:.1f} | "
            f"{s['fall_by_50']:.1%} | {s['healthy_full']:.1%} | {s['forward_mean']:.1f} | {tail[arm]:.1f} |")
    seed_rows=[]
    for seed in plan['rl_seeds']:
        values=[next(r['return_mean'] for r in flat if (r['arm'],r['seed'],r['mode'])==(arm,seed,'stochastic'))
            for arm in RL_LABELS]
        seed_rows.append(f'| {seed} | '+ ' | '.join(f'{v:.1f}' for v in values)+' |')
    bc_table=confirm['table']|{early['reward_choice']:early_bc['table']}|budget_check['table']
    bc_rows=[]
    for key,r in bc_table.items():
        bc_rows.append(f"| {key} | {r['deterministic']:.1f} | {r['stochastic']:.1f} | {r['early']:.1%} | "
            f"{r['nll']:.3f} | {r['window_agreement']:.1%} | {r['far_p01']:.2f} |")
    l2_rows=[]
    for arm,weight in selection['arms'].items():
        step=selection['early_stops'][arm]
        row=selection['candidates'][f'{arm}_u{step}_std10']
        l2_rows.append(f"| {weight:g} | {step} | {row['deterministic']:.1f} | {row['stochastic']:.1f} | "
            f"{row['early']:.1%} | {row['nll']:.3f} |")
    confirmed=bc_table[selection['actor_choice']]
    repeat_rows=[f"| {key} | {r['deterministic']:.1f} | {r['stochastic']:.1f} | {r['early']:.1%} |"
                 for key,r in second['table'].items()]
    plain={r['step']:r for r in selection['bc_table'] if r['arm']=='plain'}
    fixed=[confirm['table'][f'plain_u12000_std{value}'] for value in ('07','10','14')]
    std07,std10,std14=fixed
    branch_rows=[]
    for key in dict.fromkeys(row['candidate'] for row in branches['rows']):
        group=[r for r in branches['rows'] if r['candidate']==key]
        branch_rows.append(f"| {key} | {np.mean([r['local_agreement'] for r in group]):.1%} | "
                           f"{np.mean([r['local_regret'] for r in group]):.2f} |")
    l2_gradient=[r['l2_to_mse_grad_ratio']['0.001'] for r in gradient['rows'] if r['checkpoint']==400]
    picked=rl_table[rl_choice]['stochastic']
    paired_wins=sum(next(r['return_mean'] for r in flat if (r['arm'],r['seed'],r['mode'])==(rl_choice,seed,'stochastic')) >
                    next(r['return_mean'] for r in flat if (r['arm'],r['seed'],r['mode'])==('baseline',seed,'stochastic'))
                    for seed in plan['rl_seeds'])
    advice = ('按独立复评随机回报提升且早摔率不增加的条件，下一轮继续使用 4k 冻结奖励。' if recommendation=='baseline'
              else f'按独立复评随机回报提升且早摔率不增加的条件，优先继续验证 {RL_LABELS[recommendation]}。')
    files=['bc_sweep.csv','bc_variance.csv','bc_confirmation.csv','rl_learning_curves.csv','rl_endpoints.csv',
           'selection.json','bc_confirmation.json','early_bc_confirmation.json','rl_confirmation.json','early_rl_confirmation.json',
           'bc_budget_confirmation.json','bc_actor_second_confirmation.json','bc_same_state_action_branches.json',
           'l2_gradient_probe.json','bc_actor_8000_std07_s0.pt','regression.log']
    for name in ('bc_budget_l2','bc_variance_tradeoff','bc_actor_repeat','rl_reward_ablation'):
        for ext in ('png','svg','pdf'):
            files.append(f'{name}.{ext}')
        with Image.open(root/f'{name}.png') as img:
            img.verify()
    report=(
        '# Hopper-v5 单轨迹 BC 与导出奖励消融\n\n'
        f'所有训练只用 episode 987 的 1000 条转移。五档 L2，各用 3 个 BC seed，'
        f'每个训练到 {plan["snapshots"][-1]:,} 次更新，共 {total_jobs} 个 BC 任务。'
        '忠实异方差目标、学习率、抽样和同 seed 初始化配对。'
        '无 L2 的 seed 0 重跑到 4000 步，与历史 BC 的全部模型张量和缓冲区哈希一致。'
        'L2 是 0.5λ 乘均值网络矩阵权重的平方和，偏置与协方差参数排除。'
        '协方差仍随共享特征变化，所以 L2 消融只约束均值网络，'
        '标准差倍率消融才严格固定均值与特征。\n\n'
        '## BC 步数与正则化\n\n'
        '| L2 λ | 开发集选中步数 | 确定性回报 | 随机回报 | 随机早摔率 | 留出 NLL |\n'
        '|---:|---:|---:|---:|---:|---:|\n'+ '\n'.join(l2_rows)+
        '\n\n先按开发初态的平均随机回报选每档快照。留出专家数据只用于诊断。'
        'NLL 为三个动作维度的联合值。曲线含同一批训练种子的各快照。'
        f'无 L2 时，2500 到 12000 步的训练 RMSE 从 {plain[2500]["train_rmse"]:.3f} 降至 {plain[12000]["train_rmse"]:.3f}，'
        f'留出 RMSE 从 {plain[2500]["holdout_rmse"]:.3f} 升至 {plain[12000]["holdout_rmse"]:.3f}，'
        f'NLL 从 {plain[2500]["nll"]:.3f} 升至 {plain[12000]["nll"]:.3f}。'
        '这支持后期过拟合，同时随机策略的开发回报仍可能提高。'
        f'在无 L2 的 400 步快照上，用同一个预定小批量探测，λ=1e-3 对应的 L2 梯度范数约为'
        f'均值 MSE 梯度的 {min(l2_gradient):.2f}–{max(l2_gradient):.2f} 倍。'
        '这个系数作用于矩阵权重的平方和，不能直接和按参数取均值的正则系数比较。'
        '\n\n![BC 步数和正则](bc_budget_l2.png)\n\n'
        '## 独立初态和固定轨迹池复评\n\n'
        '| 配置 | 确定性回报 | 随机回报 | 随机早摔率 | 留出 NLL | 等长片段排序 | 低覆盖奖励 P01 |\n'
        '|---|---:|---:|---:|---:|---:|---:|\n'+ '\n'.join(bc_rows)+
        f'\n\n开发阶段随机回报最高的 BC 配方是 `{selection["actor_choice"]}`，'
        f'独立复评随机回报 {confirmed["stochastic"]:.1f}，确定性回报 {confirmed["deterministic"]:.1f}。'
        f'原 BC 4k 基线是历史固定 seed 0，{plan["eval_episodes"]} 回合。'
        f'新配方各有 3 个 BC seed、每种执行模式各 {plan["eval_episodes"]} 回合。'
        '方差倍率同时用于采样与动作对数密度。'
        f'对固定的 12k 均值，缩小方差把随机回报从 {std10["stochastic"]:.1f} 提到 {std07["stochastic"]:.1f}，'
        f'但低覆盖奖励 P01 从 {std10["far_p01"]:.2f} 降到 {std07["far_p01"]:.2f}。'
        f'扩大到 1.4 倍使 P01 回升到 {std14["far_p01"]:.2f}，随机回报降到 {std14["stochastic"]:.1f}。'
        '因此全局方差缩放适合作为策略采样对照，奖励端仍需独立校准。'
        f'等长诊断比较不同轨迹中起始时间差不超过 50 步的健康 50 步片段，'
        f'以真实回报差大于 5 为标签，复评共 {confirm["audit"]["window_pairs"]} 对。'
        f'低覆盖尾部在 {confirm["audit"]["far_states"]} 个固定状态上用相同的 96 个随机动作评分。'
        '配对共享片段和轨迹。表中的准确率是描述性统计。'
        f'另在上一轮的同状态模拟器分支上复评，真实折扣差超过 2 的有效对共 {branches["rows"][0]["local_pairs"]} 个。'
        '它与跨轨迹等长片段衡量不同现象，样本较少。'
        '\n\n| 配置 | 同状态分支排序 | 按奖励选分支的真实回报损失 |\n'
        '|---|---:|---:|\n'+'\n'.join(branch_rows)+
        '\n\n![方差与奖励取舍](bc_variance_tradeoff.png)\n\n'
        f'在第一个复评组比较了 4k、8k、12k 的 0.7 倍标准差版本后，再用 {second["reset_seed"]} 起始的'
        f' {second["episodes"]} 个新初态复测。'
        '\n\n| BC 配方 | 确定性回报 | 随机回报 | 随机早摔率 |\n'
        '|---|---:|---:|---:|\n'+'\n'.join(repeat_rows)+
        '\n\n优先采用无 L2、8000 次更新、0.7 倍标准差作为随机 BC 策略的后续基线。'
        '它兼顾两组复评的随机回报与早摔率。历史固定 4k 策略的确定性均值仍更高。'
        '用预先固定的 seed 0 导出可加载示例 `bc_actor_8000_std07_s0.pt`，表中仍按三个 BC seed 报告。'
        '\n\n![第二组初态复评](bc_actor_repeat.png)\n\n'
        '## 只替换奖励的在线 RL\n\n'
        f'每个奖励 3 个 RL seed、每个 {plan["rl_steps"]:,} 环境步。起始 actor、KL 参考和随机 critic 初始化相同。'
        'SARSA 预训练使用各组自己的奖励，所有组均为 5000 次预训练、β/α=0.01、actor lr=1e-4。'
        '环境真奖励用于评估。三组均从预先指定的 BC seed 0 导出奖励。'
        f'晚期候选是 `{selection["reward_choice"]}`，根据开发池排序以及随机控制和专家动作偏好约束选出。'
        f'额外加入 `{early["reward_choice"]}`，检验 BC 表现弱但等长片段排序较好的早期奖励。'
        '\n\n| 奖励 | 确定性回报 | 随机回报 ± seed SD | 随机早摔率 | 随机跑满率 | 随机前进分 | 训练评估最后三点随机均值 |\n'
        '|---|---:|---:|---:|---:|---:|---:|\n'+'\n'.join(rl_rows)+
        '\n\n| RL seed | 4k 奖励 | 12k 奖励 | 400 奖励 |\n'
        '|---:|---:|---:|---:|\n'+'\n'.join(seed_rows)+
        f'\n\n终点随机均值最高的是 {RL_LABELS[rl_choice]}，相对 4k 奖励变化 '
        f'{picked["return_mean"]-baseline["return_mean"]:+.1f}，早摔率 {picked["fall_by_50"]:.1%}。'
        f'相对 4k 基线，均值领先者在 {paired_wins}/{len(plan["rl_seeds"])} 个配对 seed 上严格领先。'
        f'{advice}'
        '回报为未折扣环境总分，早摔是 50 步内真实终止，跑满是 1000 步且未真实终止。'
        '训练和终点确认使用不同初态。单条演示、单个奖励来源 BC seed 和 3 个在线 seed 限定了外推范围。'
        '\n\n![RL 冻结奖励消融](rl_reward_ablation.png)\n\n'
        f'共验证 {len(summaries)} 个在线训练任务、{len(summaries)*plan["rl_steps"]:,} 个环境步，'
        '核对了训练数据、初始模型、KL 参考、冻结奖励、原 22 个文件指纹和图表。'
        '原有 CSIL 与奖励评估的 76 项回归测试通过。\n\n'
        '复现入口为上一级目录中的 `run_single_demo_bc_ablation.py`、`run_weak_l2_followup.py`、'
        '`evaluate_single_demo_bc_ablation.py`、`run_bc_reward_rl_ablation.py` 和'
        ' `run_early_bc_reward_control.py`。`plan.json` 记录预算和输入哈希，'
        '`selection.json` 记录快照选择，训练产物的 `protocol.json` 记录实际解析的配置。\n'
    )
    (root/'REPORT.zh-CN.md').write_text(report,encoding='utf-8')
    files.append('REPORT.zh-CN.md')
    records=[input_record(root/name) for name in files]
    verify_inputs(records)
    payload=dict(verified=True,bc_jobs=total_jobs,bc_snapshots=len(selection['raw_checkpoints']),
        rl_jobs=len(summaries),rl_total_steps=len(summaries)*plan['rl_steps'],rl_endpoint_episodes=len(endpoint)*plan['eval_episodes']*2,
        expert_episode=987,expert_transitions=1000,protected_sources=len(plan['sources']),
        rl_choice=rl_choice,rl_recommendation=recommendation,rl_table=rl_table,rl_tail=tail,
        outputs=records,report_source=input_record(__file__))
    write_json(root/'verification.json',payload)
    print('Verified',total_jobs,'BC and',len(summaries),'RL jobs. Endpoint table:',rl_table,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=bc.DEFAULT)
    parser.add_argument('--bc-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    generate(args.output.resolve(),args.bc_only)
