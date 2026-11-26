# Hopper-v5 单轨迹终止续值消融

2026-11-14

在 episode 987 的 10k 步对照中，负吸收态续值使终点平均真实回报上升，但增益集中在 seed 1。随机前进分接近，确定性前进分下降，两个设置都没有健康跑满的回合。终止续值能影响短程恢复，现有证据不足以把该强度作为默认设置。

## 训练协议

两组从头运行，共 6 个任务、60,000 个环境步。两组用同一个 BC4000 seed 0 checkpoint 提供 actor 起点、冻结 KL 参考和冻结奖励。唯一训练专家数据为 Minari Hopper-v5 episode 987 的 1000 条转移。每个配对 seed 使用相同的 5000 次专家 SARSA 预训、在线 warmup、优化器、采样预算和随机数初始化。CPU 单线程，actor 和 critic 学习率分别为 `1e-4` 和 `3e-4`，在线 batch 512，专家和在线各半，`β/α=0.01`、`γ=0.99`。Hopper 真奖励用于复评和诊断。

原目标在健康终止时使用零续值。处理组给吸收态每步设 `r_abs=-1`，单位是 critic 使用的原始奖励。解析续值 `V_abs=r_abs/(1-γ)=-100`，健康终止转移的 TD 目标因此减少 `γ×100=99`。纯时间截断沿用正常 bootstrap。没有改变冻结奖励或 Q 裁剪。本轮只测试一个预先指定的在线强度。这个备份方法参考 LS-IQ 的吸收态处理。 [LS-IQ §3.4](https://arxiv.org/html/2303.00599#S3.SS4)

## 同状态诊断

- **固定轨迹重评分。** 对已有 BC4000 同状态分支逐条补上吸收态收益 `γ^T V_abs`，仅在健康终止发生时计入。真实折扣回报差大于 5 的 16 对中，排序一致 **5/16→8/16**。真实表现更好且更长、更少终止的子集是 **5/15→8/15**。达到 100 步探针上限的分支只累计窗口内奖励，未估计窗口外续值。
- **训练后真实恢复。** 用共同的 BC actor 在 4 个独立初态采集 12 个物理状态。每个训练 seed 从这 12 个相同状态出发，两个终点策略各用 4 组配对动作噪声运行最多 100 步。存活率 **25.7%→30.6%**，36 个状态与 seed 的组合中，9 个改善、8 个下降，19 个持平。三个训练种子各自的变化为 **+12.5、+45.8、−43.8** 个百分点。
- **训练后 critic 偏好。** 同一状态下，两个 critic 分别交叉评分两组策略执行的首动作。对真实折扣回报相差超过 5、且高分分支更容易活到 100 步的 13 对，Q 排序一致 **12/13→8/13**。两组策略的后续动作会改变实际回报，这个有限窗口探针衡量的是首动作 Q 排序与整段分支表现的一致性。12 个物理状态在三个训练 seed 间复用。

## 10k 终点独立复评

每组每种模式 3 个训练 seed × 12 个共同初态（79000–79011）。同一初态的随机执行使用共同噪声流，± 是三个训练 seed 均值的样本标准差。真回报是环境奖励的未折扣总和，前进分是其中的前进奖励分量。

| 设置 | 执行 | 真实回报 | 前进分 | 回合步数 | 50 步内健康终止 | 健康跑满 |
|---|---|---:|---:|---:|---:|---:|
| 零终止续值 | 确定性 | 288.0 ± 97.5 | 166.8 | 122.4 | 0/36 | 0/36 |
| 负吸收态续值 | 确定性 | 344.5 ± 156.3 | 129.5 | 216.1 | 0/36 | 0/36 |
| 零终止续值 | 随机 | 294.8 ± 106.6 | 172.1 | 123.9 | 0/36 | 0/36 |
| 负吸收态续值 | 随机 | 349.9 ± 167.6 | 169.5 | 181.5 | 0/36 | 0/36 |

随机回报的配对变化按 seed 0、1、2 是 **−104.9、+349.2、−79.2**。随机总分平均增加 55.0 的同时，回合平均增加 57.6 步，前进分下降 2.6。确定性执行也只有 seed 1 的总回报提高。共同初始 actor 在训练曲线的评估初态上是 **961.1**，到 2.5k 时原组和吸收组分别是 **182.5、168.7**，早期起点退化仍在。

![终止续值训练曲线](learning_curves.png)

## 复现与验收

目标值核验覆盖普通转移、健康终止、纯时间截断、两标记同时为真四种情况。最小在线训练通过，吸收组从第 4 步 checkpoint 恢复并完成 8 步。正式六次运行均连续完成 10k，保存了回放、优化器、模型与随机数状态。核验了 22 个历史源文件指纹、三角色权重、每 seed 配对的 SARSA 后 critic、训练来源和 144 个复评回合。现有 CSIL 与奖励评估回归 **71 项通过**。

从仓库根目录运行以下 PowerShell 命令。续跑单个已中断任务时，在其命令末尾加 `--resume`，恢复处会按协议重置模拟器。

```powershell
$csilParent = 'C:/Users/14350/.codex/visualizations/2026/11/04/01a1a71b-4378-7fb2-96c9-8045e0267aca/single_demo_bc_ablation_20261114/rl/baseline/s0/protocol.json'
$csilOutput = 'artifacts/csil_absorbing_ablation_repro'
foreach ($csilArm in 'zero', 'absorbing') {
    foreach ($csilSeed in 0, 1, 2) {
        .\.venv\Scripts\python.exe -B scripts/run_csil_absorbing_ablation.py --parent-protocol $csilParent --output $csilOutput --arm $csilArm --seed $csilSeed
    }
}
.\.venv\Scripts\python.exe -B scripts/analyze_csil_absorbing_ablation.py --parent-protocol $csilParent --output $csilOutput
.\.venv\Scripts\python.exe -B scripts/plot_csil_absorbing_ablation.py $csilOutput
```

[终点逐 seed 汇总](endpoints.csv) · [复评回合](confirmation.json) · [同状态训练后结果](recovery_pairs.csv) · [固定轨迹重评分](fixed_pairs.csv) · [核验汇总](results.json)

本轮完成优先级 1。奖励负尾梯度、在线 critic 预热和单轨迹 LS-IQ/SQIL-like 仍需各自的配对训练。下一轮可继续固定 episode 987 和原终止续值，隔离奖励负尾梯度的效果。
