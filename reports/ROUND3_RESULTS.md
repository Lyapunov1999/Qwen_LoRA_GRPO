# 第三轮：LoRA 容量、SFT 学习曲线与 GRPO

**本轮最佳符合项目提交约束的权重：seed 42，Q/V rank 8、SFT 5 epochs → DAPO GRPO step 120。正式 validation 182/300（60.67%），较历史 178/300（59.33%）提高 4 道；Easy / Medium / Hard 为 100% / 72% / 10%。** Step 120 是单独标明的事后早停对照，不是预定的三 seed 240-step 实验，也不构成 GRPO 稳定提升的证据。

## 实验口径

- 使用固定 revision `7ae557604adf67be50417f59c2c2f167def9a775` 的 Qwen2.5-0.5B-Instruct。训练前校验冻结参数、LoRA A/B 和 1,000,000 参数上限。PEFT 按模块的实际 rank、alpha 和参数数量写入 `lora_modules.json`。
- 先用固定 development 划分筛选：1,680 道用于训练、120 道用于评估，每个难度留 40 道。正式训练用完整 1,800 道训练题，按 development 预定的训练长度评估 300 道官方 validation。两种准确率不混排。训练过程中记录的 accuracy 默认来自固定 72 题均衡训练样本，不代替已有模型的全量拟合诊断。
- 训练目标仍是供应 CSV 的整数终值。没有加入新样本或外部数据、没有用 validation/test 标签训练、没有用求解器做测试推理；oversampling 仅重复供应的训练题。生成一个 greedy completion，最多 128 tokens；GRPO 训练用既有 64-token rollout 上限。仓库没有可独立核实的官方 handout 或 starter notebook，固定答案约定来自项目 brief，提交列和 fallback 来自样例。没有将未确认许可的中间计算标签加入训练。
- 按 checkpoint 的 development 整体正确率选权重，同一次运行并列时取较早 checkpoint。正式阶段在训练前固定配置；在同一配置的多个 seed 上报告 paired accuracy。正式提交的候选必须完成 GRPO。

## 已有模型诊断

见 [Stage A 完整报告](ROUND3_DIAGNOSTICS.md)。历史最佳 GRPO 的 Hard 训练准确率是 **83/600（13.83%）**，官方 validation 是 **8/100**。单步乘法已接近饱和，主要缺口在两步算术，特别是 `a*b-c`。答案只有终值，不能可靠把绝大多数错误归因于优先级、括号、还是中间计算。历史最佳输出最长 7 tokens，格式无误；并非 128-token 限制导致。SFT 从 epoch 3 到 5 的训练准确率上升、官方 validation 下降：严重欠拟合和泛化差距扩大可以同时出现。

### 历史策略的采样能力

历史模型已在完整训练集上拟合，因此这个来自训练 CSV 的固定探针不代表它们的 held-out 泛化。每个难度 12 道，表中 Pass@K 是指定长度的随机采样前缀至少一次正确的题目比例，不是提交时的单次准确率。Sampled p 是 32 个采样中正确 completion 的比例。这里的设置是 T=1.0、top-p=0.95；各模型始终使用固定 parser。

| 模型 | Hard sampled p | Pass@4 | Pass@8 | Pass@16 | Pass@32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen base | 2.34% | 0/12 | 0/12 | 2/12 | 3/12 |
| Round 2 SFT epoch 3 | 15.89% | 4/12 | 5/12 | 6/12 | 7/12 |
| Round 2 SFT epoch 3 → GRPO | 19.27% | 5/12 | 5/12 | 5/12 | 5/12 |

温度 1.2 时历史 SFT 的 Hard Pass@32 为 8/12，但单次采样率从 15.89% 降为 14.84%；样本很小，不据此更换主控设置。同一个温度下，拿 pooled p=0.1589 计算的 G=32 IID 混合组概率约 99.6%，实际仅 58.3%。题目之间存在明显的成功概率差异，不能用一个 pooled p 推断每题的采样上限，也不能把差异直接归因于同题样本依赖。[SFT 的完整探针表](../outputs/round3/sampling/round2_sft_e3/summary.csv)分开报告 pooled 与逐题估计。

## Checkpoint 与 TRL 版本证据

SFT 每 epoch 功能与 GRPO 固定 optimizer-step 功能沿用原生 Trainer 保存优化器、scheduler、Trainer 和 RNG 状态。GRPO 另存用于精确续跑的 rollout 位置及必要的复用缓存。GPU 上完成了 SFT→GRPO 短流程和再次加载。CPU 上用同一固定版本的 TRL、缓存的真实 tokenizer 和小型 Qwen2 验证了不同 epoch 及 rollout 复用中途的断点续跑；与不中断训练相比最终 adapter 字节和累计计数一致。[续跑验证记录](../outputs/round3/diagnostics/resume/verification.txt)。这不是完整 GPU 训练的逐位复现测试。

已核对安装的 TRL 0.22.2 源码：原始 GRPO loss 对每条 completion 的有效 token 先平均，再对序列做平均；DAPO 对有效 completion token 的 loss 求和，以 native generation batch 的全部完成 token 数归一化。两者共享实际的裁剪实现；常用 `num_iterations=1` 且 rollout 与 optimizer 对齐时，旧 log-prob 为当前 log-prob 的 detached 值，零裁剪比例不表示未发生 optimizer 更新。PEFT 且 `beta>0` 时参考 logits 来自禁用 adapter 的 frozen base；这里的 KL 对照不是 frozen SFT reference。 `beta=0` 时不计算该 KL。

## Development：受控 SFT 曲线

固定 Q/V、alpha/r=2、microbatch 16、累积 1、constant with warmup、LR=1e-4。下表是同一批 120 道 held-out training rows 的自由生成准确率，不是正式 validation。

| Rank / alpha | 实际训练参数 | E1 | E2 | E3 | E4 | E5 | 最佳 Hard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 / 16 | 540,672 | 60.83% | 63.33% | 61.67% | 61.67% | 66.67% | 27.50% |
| 12 / 24 | 811,008 | 63.33% | 60.83% | 64.17% | 64.17% | 65.00% | 27.50% |
| 14 / 28 | 946,176 | 63.33% | 60.00% | 65.00% | 65.00% | 65.83% | 27.50% |

增加 Q/V rank 改善前几轮的部分 checkpoint，但没有改善此次对照的最高分。第 5 epoch 的差距仅 1–2 道题；不能把单一 seed 的排序当作容量上限。原 rank 8 的 8-epoch 历史对照从 E5 66.67% 降至 E8 65.83%，不重复该独立运行。rank 10/13 在实际固定模型上分别核验为 675,840 与 878,592 个可训练参数，但没有训练成绩，不作插值结论。[全部五档实测参数](../outputs/round3/diagnostics/lora_rank_budget.csv)。

同 rank 8 的 2e-4 E5 最佳 65.00%（Hard 30.00%），3e-4 最佳 65.83%（E3 与 E4 整体并列；Hard 分别为 25.00% 和 30.00%）。两者都未胜过 1e-4 的整体 66.67%，尽管采样误差范围内更偏向 Hard 的权衡值得分开看。

只换 cosine 到同一五轮 horizon，最佳为 E4 的 64.17%（Hard 22.50%）。用相同 946,176 参数改为 Q/K/V/O rank 7、alpha 14，最佳 E4 65.83%（Hard 25.00%）；与 Q/V rank 14 的最高总分相同，但后者 Hard 27.50%。两个近预算满载结构均没有超过 rank 8。这里只控制比较了 cosine；没有把历史同时改 scheduler、microbatch、训练长度的两轮对照解释成 scheduler 的独立作用。

同样 525 个 optimizer steps 下，SFT 将 Medium 与 Hard 各增加一份训练采样、保留每道 Easy，最佳 65.83%（Hard 27.50%，第 350 step）；没有超过均匀采样 66.67%。样本重复改变每个 epoch 的大小，因此按 optimizer-step 预算对照，而不是把三轮直接当作与均匀 SFT 的三轮可比。

## 最佳 development SFT 的采样诊断

从仅使用 1,680 条训练样本拟合的 rank 8 / E5 权重出发，另在 **72 道真正 held-out development 题**（每难度 24）测量。Hard greedy 答对 4/24；在 T=1.0、top-p=0.95 时，32 次独立采样的正确 completion 比例是 135/768（17.58%），Pass@4/8/16/32 分别为 **8/24、11/24、14/24、17/24**。仍有 7 道一次都未采到正确答案。T=0.9、top-p=0.9 的 Pass@32 为 14/24；提高到 T=1.2、top-p=0.95 仍是 17/24，但正确 completion 比例下滑到 15.49%。三套设置的 6,912 个输出均通过格式检查，未截断。

G=32 在该 held-out 探针上实际有 16/24 个混合奖励 Hard groups、5/24 个 Medium、0/24 个 Easy；给每题独立估计成功率比用 pooled p 更接近观察（Hard 约 58.7% 对比 pooled 99.8%），但小样本 plug-in 不等于检验独立性。这个缺口给 GRPO 留出可测试空间，也说明增大采样不能解决所有难题；Pass@K 不等于正式 greedy 分数。

用同一组 72 道**已见训练题**、64-token rollout 上限、每个 G 独立采样，测量成本（包含 EOS 的实际生成 token；时间只包括该次 decode，不是优化时间）：

| G | Completions | 生成 tokens | Decode 秒 | 混合组（Easy / Medium / Hard） | 混合组 / 千 tokens | 混合组 / 秒 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 576 | 3,922 | 4.79 | 17/72（0 / 8 / 9） | 4.34 | 3.55 |
| 16 | 1,152 | 7,848 | 5.65 | 24/72（0 / 8 / 16） | 3.06 | 4.24 |
| 32 | 2,304 | 15,701 | 8.09 | 27/72（0 / 8 / 19） | 1.72 | 3.34 |

大组在固定 prompt 数下发现更多混合组，但单位实际生成 token 的回报下降；这个单次 decode 配置下 G16 吞吐最好。以训练的 32 completions/optimizer step 固定预算，G8/G16/G32 每步分别只能容纳 4/2/1 组，所以不能用混合比例直接代替有效组总数。未见截断，G32 仅有 1 个格式错误。参见 [Pass@K 曲线](../outputs/round3/sampling/selected_sft/exploration.png)和 [独立组成本](../outputs/round3/sampling/selected_sft_matched/performance.csv)。

## Development：GRPO 学习曲线

主控从上面的 rank 8 / E5 开始，G=8、LR 1e-5、DAPO、group scaling、binary reward、无 KL、无 rollout reuse，恒定学习率的 warmup 为 3 steps。起点 80/120（66.67%），Hard 11/40。

| Optimizer step | Overall | Hard | Fresh groups | Mixed groups | Generated tokens | 累计阶段秒 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 65.83% | 27.50% | 160 | 44 | 8,430 | 19.4 |
| 80 | 65.83% | 27.50% | 320 | 75 | 16,922 | 42.1 |
| 120 | 67.50% | 30.00% | 480 | 115 | 25,375 | 64.8 |
| 160 | 66.67% | 27.50% | 640 | 167 | 33,831 | 87.2 |
| 200 | 66.67% | 27.50% | 800 | 214 | 42,462 | 109.8 |
| 240 | 68.33% | 30.00% | 960 | 256 | 50,959 | 132.1 |
| 280 | 67.50% | 30.00% | 1,120 | 293 | 59,363 | 154.1 |
| 320 | 68.33% | 30.00% | 1,280 | 335 | 67,704 | 176.3 |

主控最早在 step 240 达到 82/120（修正 3 道、退步 1 道；Hard 分别为 2 和 1），step 320 并列。Native entropy 的第一个和最后一个日志窗口分别为 0.145 和 0.171，不支持明显的熵崩塌。短跑和单个 seed 的变化不构成稳定提升的证据；特别是不能只看 reward、梯度或采样正确率。表中墙钟包含此前发生的 checkpoint 评估；当前评估产生的耗时计入后续 checkpoint 或阶段总耗时。

### Group size 的匹配预算

| 对照 | G=8 | G=16 | 结论 |
| --- | --- | --- | --- |
| 80 steps、各 2,560 completions、约 42 秒 | 75/320 混合组，16,922 tokens | 55/160，16,871 tokens | G16 比例从 23.44% 提高到 34.38%，但混合组绝对数减少 20 |
| 各 320 prompts | 75 混合组，16,922 tokens、42.1 秒 | 94 混合组，33,850 tokens、86.3 秒 | 相同 prompts 得到额外 19 个混合组，约需双倍 token 和墙钟 |
| 160 steps、各 5,120 completions | 167/640 混合组，33,831 tokens | 94/320，33,850 tokens | G16 仍高比例、低绝对数；两者最终准确率都为 66.67% |

早期 DAPO 和原始 GRPO 的 80-step 对照最后均为 65.83%，原始 loss 在 step 40 与 SFT 起点持平；**没有分离出 DAPO 更优的证据**，因为未将原始 loss 也延长到 240。Medium/Hard oversampling 把混合组从 75/320 提高到 111/320，最终准确率仍没有改善。无 scaling 维持起点；低 LR、少量格式奖励和 KL-to-base 未在短对照中看到增益。这里没有把更多有效组等同于更好模型，也没有把 80-step 的失败解释为更长训练必然失败。

第二个 SFT 起点（rank 14 E5）从 65.83% 到 40-step 的 66.67%，80-step 回到 65.83%，Hard 从 27.50% 降到 25.00%。本轮只将最佳 dev 主控路线提升到正式验证，不从正式验证学习 warmup、奖励或停止步数。提升配置固定为 Q/V rank 8、SFT LR 1e-4 × 5 epochs，再接 DAPO GRPO LR 1e-5 × 240 steps（保留 3 warmup steps）。三个完整管线 seeds 预定为 42、123、777。

## 正式验证：切分差异

Development 的 40 道 Medium 有 24 道单步乘法，而正式 validation 是 50/100；rank 8 E5 在 development 的单步乘法为 23/24、复合式为 6/16。把 development 中六种表达式按同权重重算，SFT 的 66.67% 约为 64.56%；题型构成仍不能解释 Hard 的大幅差距。比如 seed 42 在 development 的两个 Hard 子型是 7/22 和 4/18，而同配置、全量训练后的正式 validation 是 3/50 和 1/50。切分同时改变题目和训练数据，不能把差距全部归于模型优化或某一种数值分布；下一轮更可靠的筛选应按六种形状分层并重复训练内切分。

### 预定的 240-step 三 seed 对照

| Seed | SFT overall（Medium / Hard） | GRPO overall（Medium / Hard） | 修正 / 退步 | 净变动 | Exact paired p |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 57.33%（68% / 4%） | 58.67%（70% / 6%） | 7 / 3 | +1.33 pp | 0.344 |
| 123 | 57.67%（68% / 5%） | 57.67%（67% / 6%） | 4 / 4 | 0.00 pp | 1.000 |
| 777 | 60.33%（71% / 10%） | 59.00%（69% / 8%） | 0 / 4 | −1.33 pp | 0.125 |

三个 seed 的 Easy 均为 100%。SFT 整体 **58.44% ± 1.64 pp**，240-step GRPO 整体 **58.44% ± 0.69 pp**（均为样本标准差），同 seed 的提升平均 **0.00 ± 1.33 pp**。Hard 平均从 6.33% 到 6.67%，不足以证明稳定提升。60.33% 的 seed 777 是本轮最佳 SFT，但它本身不满足 GRPO 提交要求。原定长度 240 的最佳新合规模型是 seed 777 的 59.00%，仍比历史 59.33% 少一题。这里报告的 McNemar 检验按每个 seed 的同题正确性配对，不把重复出现的 300 道题视作 900 道独立样本。

### 事后早停对照：只检查共同的 step 120

看到 step 240 在三个 seed 上分别改善、持平和下降后，用 development **首次高于 SFT 起点**的第 120 步作一次固定的补充检查。三个 seed 均使用已保存的同一步，没有重新训练或遍历其余正式 checkpoints。主实验的 240-step 结果未替换。

| Seed | Step 120 overall | Easy / Medium / Hard | 对 SFT 修正 / 退步 | 对 SFT 净变动 |
| ---: | ---: | ---: | ---: | ---: |
| 42 | **60.67%** | 100% / 72% / 10% | 10 / 0 | +3.33 pp |
| 123 | 58.00% | 100% / 67% / 7% | 2 / 1 | +0.33 pp |
| 777 | 59.00% | 100% / 68% / 9% | 1 / 5 | −1.33 pp |

早停平均 59.22% ± 1.35 pp，配对净提升 +0.78 ± 2.36 pp（样本标准差）；仍有一个 seed 下降。选出的 seed 42 相对历史最佳修正 6 道、退步 2 道，双侧精确配对 p=0.289；Medium 净增 2 道，Hard 净增 2 道。60.67% 是本次可复现的**选中验证结果**，不是独立测试也不能证明全面改进。相较同 seed 的 SFT，选中权重的有效 LoRA 矩阵变化范数为 0.08188，约为起点范数的 4.27%；seed 777 在 step 240 变化为 0.09268（4.78%）但准确率下降，说明更新幅度不能替代实际正确性。

最佳 SFT（seed 777）的全训练集是 63.78%，Hard **110/600（18.33%）**；正式 validation 是 60.33%，Hard 10%。较历史 SFT 的 Hard 拟合有所提高，但即使在训练题上仍答错约五分之四，说明组合算术未被可靠掌握。可验证的后续方向是按表达式形状重复内部切分，在固定 token/时间预算下重试早停策略；只有规则明确允许时，才应对照来源受限且经过验证的中间推理监督。未测的 rank 10/13 成绩、linear schedule、梯度定向 rank、基于经验概率的全训练集采样，以及 frozen-SFT KL reference，不应被当作负面结论。

获选 GRPO 的全训练集是 **64.67%**，Hard **114/600（19.00%）**、正式 validation 为 10%，Hard 拟合差距为 9 pp。正式 validation 的 28 个 Medium 和 90 个 Hard 错误全部是没有可靠操作级归因的复合式错误，而不是格式错误。参见 [最终候选逐题和分类](../outputs/round3/diagnostics/finalists/medium_hard_errors.csv)和[代表例](../outputs/round3/diagnostics/finalists/representative_errors.csv)。

## 产物与提交校验

- [完整实验表](../outputs/round3/experiment_results.csv)包括历史与本轮的 182 条 checkpoint 记录；[固定 240 步的配对表](../outputs/round3/confirmation.csv)与[补充 120 步的配对表](../outputs/round3/early_stop_confirmation.csv)分开保存。
- 图：[SFT 学习曲线](../outputs/round3/plots/sft_learning_curves.png)、[GRPO 四种预算口径](../outputs/round3/plots/grpo_learning_curves.png)、[rank/预算/LR](../outputs/round3/plots/sft_rank_budget_and_lr.png)、[训练与 validation](../outputs/round3/plots/training_validation_gap.png)、[正式验证分难度](../outputs/round3/plots/accuracy_by_difficulty.png)、[Pass@K](../outputs/round3/sampling/selected_sft/exploration.png)、[奖励方差与有效组](../outputs/round3/plots/grpo_reward_diagnostics.png)。
- 权重：[最佳 SFT](../outputs/round3/formal_sft_s777/final_adapter)、[获选 GRPO](../outputs/round3/formal_grpo_s42/best_adapter)、[获选的完整 checkpoint](../outputs/round3/formal_grpo_s42/grpo/checkpoint-120)。各阶段最后权重与最优权重分别保存。
- [提交 CSV](../outputs/round3/submission.csv)含模板原顺序的 600 个唯一 ID，只有 `id,answer`，无 fallback。获选 adapter 重新加载后复现 300/300 条 validation completion。[独立校验与 SHA-256](../outputs/round3/submission_verification.json)。**未上传 Kaggle。**

## 复现命令

在仓库根目录，从每次运行保存的原始 YAML 重跑所有正式对照，而不会覆盖本轮权重。Python 环境按 [README](../README.md) 安装。以下 PowerShell 命令使用已有模型缓存。

```powershell
$env:HF_HUB_CACHE = Join-Path (Get-Location) '.hf-cache'
$env:HF_HUB_OFFLINE = '1'
$archive = 'outputs/round3'
$replay = 'outputs/round3_replay'
$py = '.\.venv-312\Scripts\python.exe'

foreach ($run in Get-ChildItem $archive -Directory -Filter 'sft_*_dev') {
    & $py train.py --config "$($run.FullName)/original_config.yaml" --dev --output-dir "$replay/$($run.Name)"
    if ($LASTEXITCODE) { throw "SFT failed: $($run.Name)" }
}
foreach ($run in Get-ChildItem $archive -Directory -Filter 'grpo_*_dev') {
    $meta = Get-Content "$($run.FullName)/metadata.json" -Raw | ConvertFrom-Json
    $start = Split-Path (Split-Path $meta.warm_start_adapter -Parent) -Leaf
    & $py train.py --config "$($run.FullName)/original_config.yaml" --dev --warm-start-adapter "$replay/$start/best_adapter" --output-dir "$replay/$($run.Name)"
    if ($LASTEXITCODE) { throw "GRPO failed: $($run.Name)" }
}
foreach ($seed in 42,123,777) {
    & $py train.py --config "$archive/formal_sft_s$seed/original_config.yaml" --output-dir "$replay/formal_sft_s$seed"
    if ($LASTEXITCODE) { throw "Formal SFT failed: $seed" }
    & $py train.py --config "$archive/formal_grpo_s$seed/original_config.yaml" --warm-start-adapter "$replay/formal_sft_s$seed/final_adapter" --output-dir "$replay/formal_grpo_s$seed"
    if ($LASTEXITCODE) { throw "Formal GRPO failed: $seed" }
}

$adapter = "$replay/sft_r8_dev/best_adapter"
& $py explore.py --adapter $adapter --split development --per-difficulty 24 --group-sizes 4 8 16 32 --sampling 1.0:0.95 0.9:0.9 1.2:0.95 --batch-size 4 --out-dir "$replay/sampling/selected_sft"
& $py explore.py --adapter $adapter --split optimization --per-difficulty 24 --group-sizes 8 16 32 --sampling 1.0:0.95 --independent-groups --max-new-tokens 64 --batch-size 4 --out-dir "$replay/sampling/selected_sft_matched"
& $py plot_explore.py --experiment "$replay/sampling/selected_sft"
& $py plot_explore.py --experiment "$replay/sampling/selected_sft_matched"
& $py plot_round3.py --root $replay
$dirs = Get-ChildItem $replay -Directory | Where-Object { Test-Path "$($_.FullName)/metadata.json" }
& $py compare_runs.py @($dirs.FullName) --output "$replay/experiment_results.csv"
```

历史 checkpoints、训练集评估、错误检查及 LoRA 权重复现见 [历史诊断](ROUND3_DIAGNOSTICS.md)。完整 Trainer 续跑按 README 指定原输出目录、最新 checkpoint、原训练标志和 warm-start 权重；不要用新目录模拟续跑。

获选权重与提交可直接通过已保存的 checkpoint 复现：

```sh
python evaluate.py --adapter outputs/round3/formal_grpo_s42/grpo/checkpoint-120
python submit.py --adapter outputs/round3/formal_grpo_s42/best_adapter --output outputs/round3/submission.csv
```
