# Hopper 单轨迹 CSIL 实验归档

这组实验固定使用 Minari Hopper-v5 的 episode 987，共 1,000 条转移。BC2750 和 BC4000 分别表示导出冻结奖励时的 BC 更新次数。在线 RL 使用同一个 BC4000 actor 起点和 KL 参考，只改变奖励来源。这里整理了训练实现、指标定义、逐对诊断、曲线和可重跑入口。

## 已有结果

| 问题 | 结果 | 证据 |
|---|---|---|
| 人工偏好是否一致 | medium-replay AUC 为 0.790 / 0.775，medium-expert 为 0.668 / 0.642，依次为 BC2750 / BC4000 | [偏好与环境分数统计](../../artifacts/csil_pbrl_score_relationship_20261116/REPORT.zh-CN.md) |
| 环境高分是否得到更高奖励 | medium-replay 的 Spearman ρ 为 −0.281 / −0.264，medium-expert 为 +0.170 / +0.095 | [逐片段分数](../../artifacts/csil_pbrl_score_relationship_20261116/segments.csv) |
| 同状态恢复是否排对 | 非贪心候选、两支都活到 100 步且位移差至少 25 cm 的 559 对上，BC2750 / BC4000 一致率为 99.1% / 89.1% | [快照筛选](../../artifacts/csil_reward_snapshot_screen_20261116/REPORT.zh-CN.md) |
| BC2750 能否改善在线训练 | 35k–50k 四点评估随机真实回报均值为 503.3，BC4000 为 816.3。BC2750 60k 的随机真实回报为 752.2 | [60k RL 报告](../../artifacts/csil_bc2750_rl60k_20261116/REPORT.zh-CN.md) |
| 负终止续值能否稳定改善 | 从 30k 加入 −100 续值后，35k–50k 随机真实回报平均低 152.9 分 | [配对续训](../../artifacts/csil_terminal_continuation_20261115/REPORT.zh-CN.md) |

人工偏好 AUC 使用人选哪一段作为标签。Spearman 衡量环境回报与学习奖励的秩关系。同状态一致率来自受控模拟器分支。在线真实回报来自实际策略 rollout。固定分支池上的快照筛选属于开发诊断，候选效果最终由多 seed 的在线训练检验。

## 代码入口

- [冻结奖励和 BC 策略](../../module/coherent.py)、[Acme-tail 密度与网络](../../csil_reference/models.py)、[参考 learner](../../csil_reference/learner.py) 和 [actor / KL / reward 三角色隔离](../../reward_benchmark/learner.py)。
- [2750–4000 加密快照筛选](../../scripts/screen_csil_reward_snapshots.py)、[同状态多步干预](../../scripts/diagnose_csil_same_state_windows.py)、[A/B/C 与置信区间](../../scripts/diagnose_csil_pbrl_preference_channels.py)、[PbRL 环境分数统计](../../scripts/analyze_pbrl_csil_score_relationship.py)。
- [原 60k 训练脚本](../../scripts/run_csil_bc2750_rl.py) 和 [30k 分叉终止续值实验](../../scripts/run_csil_terminal_continuation.py)。原始脚本和 JSON 收据保留当时的本机路径，跨机器训练可使用下方相对路径入口。

## 重跑在线训练

在仓库根目录创建 Python 3.10+ 环境，安装 Gymnasium MuJoCo 运行时。归档提供原 BC2750、BC4000 奖励 checkpoint 和 episode 987 演示，文件摘要见清单。

```bash
python -m pip install -r requirements-native-fixed-bc.txt
python experiments/csil_single_demo/run_rl.py --reward bc2750 --seed 0 --steps 60000
```

将 `--seed` 分别设为 0、1、2，按相同预算分别训练。`--reward bc4000` 使用同一配方和角色起点作对照。`--smoke` 用两次 critic 预训和 10 个在线环境步验证安装。`--resume` 恢复完整模型、回放、优化器、RNG 和模拟器状态。输出默认位于 `runs/csil_single_demo`。

[recipe.json](recipe.json) 给出解析后的训练配置。原实验的 batch 为 512，专家占比 50%，critic SARSA 预训 5,000 次，γ=0.99，β/α=0.01，actor / critic 学习率分别为 1e-4 / 3e-4。在线 1,024 步后开始更新，沿用原零终止续值，30k 按历史协议重置一次环境。每 5k 用共同初态 76000–76011 做确定性和随机复评。

## 结果和输入

`artifacts/` 下保留报告、JSON、CSV 和图表。超过 2 MB 的逐对 CSV 使用 `.csv.gz`，可用 Python 的 `gzip.open` 或 pandas 的 `read_csv` 读取。训练存档清单给出本地保留的历史存档和原始轨迹数据的 SHA256。[文件清单](publication_manifest.json) · [原始来源清单](source_inventory.json) · [本地历史大文件清单](local_asset_inventory.json)

PbRL 数据采用公开 Preference Transformer 的打包版本。原始 eval 分别重复完整文件的最后 50 对和 10 对。下载地址固定在 commit `8037b84c57c10383cc7b628a39c4f66b7e16358b`，通过 SHA256 核验。

```bash
python experiments/csil_single_demo/prepare_pbrl.py --with-d4rl
python experiments/csil_single_demo/validate.py
python -m pytest tests_native/test_csil_reference.py tests_native/test_csil_components.py tests_native/test_bc_reward_source_diagnostics.py
```

`prepare_pbrl.py` 下载两套人工偏好 NPZ，`--with-d4rl` 另外下载原始回放以恢复片段的真实奖励。历史分析脚本的输入路径记录在原始 JSON 中，重新计算时可据本地数据目录显式指定。可移植入口的短跑验证及原有测试结果记录在 [验证收据](validation.json)。
