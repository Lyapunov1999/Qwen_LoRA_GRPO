# 第三轮 · 已有模型诊断（Stage A）

这份报告使用保存的第一、二轮权重和正式 validation 逐题预测；补做了同一解码协议下的全部 1,800 条训练题评估。训练集结果是拟合诊断，不是模型泛化指标。每题仅贪心生成一次，新增 token 上限 128，沿用仓库同一终行解析规则；未使用测试标签，也未将算术规则接入评估或推理。

## 训练集与正式 validation

每个难度分别有 600 道训练题和 100 道 validation 题。差值为训练准确率减去正式 validation 准确率，单位百分点。

| Checkpoint | Train | Train Easy / Medium / Hard | Validation | Validation Easy / Medium / Hard | 总体差值 | Hard 差值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen base | 49.39% | 98.50% / 46.83% / 2.83% | 47.67% | 98% / 42% / 3% | +1.72 | −0.17 |
| Round 1 SFT | 55.06% | 99.83% / 59.33% / 6.00% | 53.00% | 99% / 57% / 3% | +2.06 | +3.00 |
| Round 2 SFT epoch 1 | 56.78% | 99.67% / 62.33% / 8.33% | 54.67% | 99% / 60% / 5% | +2.11 | +3.33 |
| Round 2 SFT epoch 3 | 60.78% | 99.83% / 70.00% / 12.50% | 58.00% | 100% / 66% / 8% | +2.78 | +4.50 |
| Round 2 SFT epoch 5 | 62.06% | 100% / 72.00% / 14.17% | 57.33% | 100% / 68% / 4% | +4.72 | +10.17 |
| Round 2 epoch 3 → GRPO | 62.00% | 100% / 72.17% / 13.83% | 59.33% | 100% / 70% / 8% | +2.67 | +5.83 |

Hard 在见过的训练题上也极少答对：即使训练准确率最高的历史权重，也仅答对 85/600 道 Hard。主要瓶颈并不是只在留出集出现的泛化失败；现有配置首先没有拟合好两步算术。Epoch 3 → 5 的训练和 validation 同时向不同方向变化，尤其在 Hard（训练 +1.67 pp，validation −4 pp），也有继续训练后泛化差距扩大的迹象。但这只有一个训练 seed 和 100 道 Hard validation，不能单独区分过拟合、优化目标、容量和采样策略的作用。

Round 2 epoch 3 → GRPO 在同一批 validation 题上修正 5 道、弄错原答对的 1 道，六次正确性变化全在 Medium（双侧精确 McNemar，p=0.21875）。Hard 有 22 条输出改变，但没有一道从错变对或从对变错。在训练集，修正 36 道、退步 14 道；Hard 分别是 13 和 5。这一历史 seed 有收益，但不能证明 GRPO 稳定改善正式 validation。

![训练集与 validation 对照图](../outputs/round3/diagnostics/accuracy/train_validation_gap.png)

## 题目结构和错误证据

训练和 validation 都恰好有以下六类表达式；每类分别为 300 和 50 道。操作数位数、步骤数、括号、答案位数和 prompt 长度互相相关，这里的分桶是描述性的，不是长度或括号的因果效应。表中准确率来自历史最好的 GRPO 权重。

| 难度 | 表达式 | 步数 | 嵌套深度 | 表达式字符 | Prompt tokens | 训练答案位数范围 | Train 正确 | Validation 正确 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Easy | `a + b` | 1 | 0 | 7 | 53 | 2–3 | 300/300 | 50/50 |
| Easy | `a - b` | 1 | 0 | 7 | 53 | 1–2 | 300/300 | 50/50 |
| Medium | `a * b` | 1 | 0 | 6 | 52 | 2–3 | 298/300 | 49/50 |
| Medium | `a + b * c` | 2 | 0 | 10 | 55 | 2–3 | 135/300 | 21/50 |
| Hard | `a * b - c` | 2 | 0 | 12 | 57 | 3–4 | 18/300 | 1/50 |
| Hard | `(a - b) * c` | 2 | 1 | 13 | 57 | 1–3 | 65/300 | 7/50 |

所有题的最大操作数位数都为 2，且没有除法；不能据此比较大操作数或除法能力。带括号 Hard 比不带括号的 Hard 表现更好，不能把失败简单归因于括号。正式 validation 中四位数答案仅答对 1/40；四位数集中在 `a*b-c`，所以位数与表达式结构的影响无法单独分离。在两类上带有近乎满分的单步运算与很差的多步运算同样说明，只用 Easy/Medium/Hard 会遮住 Medium 两个子集的巨大差异。当前数据也没有独立的两位数乘两位数单步题，无法把 `a*b-c` 的低分拆成乘法规模和两步组合的独立贡献。

最好的历史 GRPO 在正式 validation 上没有格式错，生成最长 7 tokens，均值 5.66（Hard 6.24），远未到 128。Medium 的 30 个错中，1 个是单步乘法错误，29 个出现在两步式且不能可靠归因；Hard 的 92 个错都是未能可靠归因的两步式错误。训练集的 517 个 Hard 错中，7 个的最终数值恰好等于一个子运算的结果（1.35%），另 510 个没有被定义的诊断指纹命中。模型只输出 `FINAL` 时，数值恰好匹配某个错误路径不等于观测到该推理过程；没有为优先级、漏步、中间算术、正确推导但末行出错等原因编造占比。

| Checkpoint / ID | 表达式 | 标准值 → 模型值 | 可观察证据 |
| --- | --- | --- | --- |
| Round 2 GRPO / `validation_0191` | `56 * 9` | 504 → 464 | 单步乘法答错。 |
| Round 2 GRPO / `validation_0004` | `50 + 8 * 9` | 122 → 126 | 两步式终值错误；无推理过程。 |
| Round 2 GRPO / `validation_0003` | `66 * 78 - 26` | 5122 → 5044 | 两步式终值错误；无推理过程。 |
| Round 2 GRPO / `validation_0006` | `(75 - 23) * 7` | 364 → 360 | 两步式终值错误；无推理过程。 |
| Frozen base / `validation_0020` | `72 * 85 - 44` | 6076 → 6120 | 数值与只做第一步乘法一致，但非因果证明。 |

## SFT 实际监督与 mask

用当前安装的 TRL 0.22.2 数据准备方法和 collator 检查了全部 1,800 条训练样本，无需重新训练或加载模型。真实监督内容只有终值，例如 `33 * 50 - 83` → `FINAL: 1567`、`54 + 5 * 9` → `FINAL: 99`、`66 - 41` → `FINAL: 25`。没有自然语言推理或中间算式。所有 EOS 均参与监督；没有 user/system prompt token 或 padding token 参与损失（本次分批审计覆盖 6,960 个 padding 位置）；最长全序列 66 tokens，小于配置的 256，未发生截断。SFT 与 GRPO user prompt 完全相同。TRL 用不附加 generation prompt 的聊天序列长度界定 completion，因此同时监督每条样本的 3 个 assistant header token（总计 5,400 个）；生成时这个 header 作为前缀预填，而不是模型需要重新生成的内容。

目前没证据表明增加 128-token 预算能挽救这些过早结束的历史预测。训练监督本身不要求执行显式分步计算。是否能生成训练题的算术过程作为监督，仍应和官方规则证据分开判断：仓库现有 CSV 只有终值，没有官方 handout 或 starter notebook 明文确认人工/程序构造的过程标签可用；此诊断没有将这些标签加入训练。

## LoRA 有效权重变化

逐模块加载存档的 A、B 张量，按 PEFT 保存的 rank 与 alpha 计算有效低秩权重 `W = (alpha/r) BA`。聚合范数是各模块 Frobenius 范数的平方和开根，不是先平均相对比例。

| 变化 | 有效起点范数 | 有效终点范数 | 有效差值范数 | 相对起点 | Q / V 差值范数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold → Round 2 SFT epoch 3 | 0 | 1.51225 | 1.51225 | — | 1.41205 / 0.54132 |
| Round 2 SFT epoch 3 → GRPO | 1.51225 | 1.52439 | 0.07299 | 4.83% | 0.06821 / 0.02597 |

Cold 以 PEFT 的零初始化 B 推得有效权重为零；原始随机 A 未存档，无法计算其参数变化。历史 GRPO 的 24 层均发生有效权重变化，层级差值范数约 0.01200–0.02097，不是完全没有更新。Magnitude 不能说明更新方向是否有益；这里看到小幅有效更新伴随 Medium 的有限收益，而 Hard 的正式验证正确性不变。

原有 Trainer history 保存的是日志时点的**全局、裁剪前**梯度范数，而非每步或逐层梯度。SFT 只纳入 epoch 3 checkpoint（step 339）之前的 34 个日志（最后一个在 step 330）：中位数 1.3457，P90 2.5593，范围 0.6836–17.2777，无零值。GRPO 共有 17 个日志（step 1–160）：中位数 2.4443，P90 4.1588，范围 0–5.2386，其中 6 个为零。这里不能把 6/17 推成所有 optimizer steps 的零梯度概率，也不能直接比较不同损失标度下的梯度强度；历史文件没有逐层梯度，可用的是上面的逐层权重运动。

## 固定答案似然和熵

用同一冻结 base、SFT epoch 3 和 GRPO checkpoints，在 24 条按六种表达式分层抽取的训练题上使用 CPU FP32 计算 token 概率。每个模型拿到相同的 prompt 和相同的已知正确前缀，统计正确终行和 EOS 的 teacher-forced log probability；没有对 logits 加温度或 top-p，也没有使用 validation 或 test 标签。下表是答案数位位置的每 token 均值（单位 nats，每题先求均值）；熵按整个词表计算。

| Policy | 总体正确数位 log p | Hard 正确数位 log p | 总体数位熵 | Hard 数位熵 |
| --- | ---: | ---: | ---: | ---: |
| Frozen base | −1.0765 | −1.6622 | 0.6392 | 1.4468 |
| SFT epoch 3 | −0.3654 | −0.9046 | 0.4219 | 0.9509 |
| SFT → GRPO | −0.3295 | −0.8468 | 0.3862 | 0.8983 |

GRPO 在这个训练探针中小幅提高了正确数位的条件概率，也使分布更集中。探针只有 8 道 Hard，且给定正确前缀；它不能证明模型能自主生成正确的完整答案。实际 Hard validation greedy 仍然是 8/100。这些是同一轨迹的诊断，不是独立种子。

## 数据产物和复现

- [总体与分难度准确率](../outputs/round3/diagnostics/accuracy/accuracy_by_difficulty.csv)、[训练–验证差异](../outputs/round3/diagnostics/accuracy/train_validation_gap.csv)、[按形状和数值特征分桶](../outputs/round3/diagnostics/accuracy/accuracy_by_feature.csv)、[题目结构](../outputs/round3/diagnostics/accuracy/dataset_structure.csv)、[生成长度](../outputs/round3/diagnostics/accuracy/generation_lengths.csv)。
- [错误比例](../outputs/round3/diagnostics/accuracy/medium_hard_error_counts.csv)、[逐题错误](../outputs/round3/diagnostics/accuracy/medium_hard_errors.csv)、[代表性错误](../outputs/round3/diagnostics/accuracy/representative_errors.csv)、[配对纠正/退步](../outputs/round3/diagnostics/accuracy/paired_comparisons.csv)。
- [监督样本、token 和 mask](../outputs/round3/diagnostics/supervision/sft_supervision.json)、[SFT 权重变化](../outputs/round3/diagnostics/adapter_round2_sft/adapter_summary.csv)、[GRPO 权重变化](../outputs/round3/diagnostics/adapter_round2_grpo/adapter_summary.csv)、[逐模块 GRPO 权重变化](../outputs/round3/diagnostics/adapter_round2_grpo/adapter_by_module.csv)。
- [历史梯度范数分布](../outputs/round3/diagnostics/gradients/logged_gradient_norms.csv)、[固定答案似然与熵（分层汇总）](../outputs/round3/diagnostics/likelihood/fixed_target_likelihood_summary.csv)、[固定答案似然与熵（逐题）](../outputs/round3/diagnostics/likelihood/fixed_target_likelihood_by_example.csv)。

在仓库根目录，从已生成的逐题预测复现（PowerShell，使用 README 中的 Python 环境）：

```powershell
$snapshot = '.hf-cache/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775'
$validation = [ordered]@{
  base = 'outputs/base/validation'
  round1_sft = 'outputs/sft/validation'
  round2_sft_e1 = 'outputs/improve/full_sft_attention/validation_epoch_1'
  round2_sft_e3 = 'outputs/improve/full_sft_attention/validation_epoch_3'
  round2_sft_e5 = 'outputs/improve/full_sft_attention/validation'
  round2_grpo = 'outputs/improve/grpo_full_epoch3/validation'
}
$options = @('predictions', '--tokenizer', $snapshot, '--out-dir', 'outputs/round3/diagnostics/accuracy',
             '--pair', 'val_round2_sft_e3=val_round2_grpo', '--pair', 'train_round2_sft_e3=train_round2_grpo')
foreach ($key in $validation.Keys) {
  $options += @('--prediction', "val_${key}=$($validation[$key])/predictions.csv")
  $options += @('--prediction', "train_${key}=outputs/round3/diagnostics/train_${key}/predictions.csv",
                '--gap', "train_${key}=val_${key}")
}
python diagnose.py @options
python diagnose.py supervision --config outputs/improve/full_sft_attention/resolved_config.yaml --tokenizer $snapshot --out-dir outputs/round3/diagnostics/supervision
python diagnose.py adapter --after outputs/improve/full_sft_attention/sft/epoch_3 --out-dir outputs/round3/diagnostics/adapter_round2_sft
python diagnose.py adapter --before outputs/improve/full_sft_attention/sft/epoch_3 --after outputs/improve/grpo_full_epoch3/final_adapter --out-dir outputs/round3/diagnostics/adapter_round2_grpo
python diagnose.py gradients --history 'sft=outputs/improve/full_sft_attention/sft/history.json' --through-step 'sft=339' --history 'grpo=outputs/improve/grpo_full_epoch3/grpo/history.json' --out-dir outputs/round3/diagnostics/gradients
$env:HF_HUB_CACHE = Join-Path $pwd '.hf-cache'
$env:HF_HUB_OFFLINE = '1'
python diagnose.py likelihood --before outputs/improve/full_sft_attention/sft/epoch_3 --after outputs/improve/grpo_full_epoch3/final_adapter --out-dir outputs/round3/diagnostics/likelihood
```

需要从历史权重重新生成全部训练预测时：

```powershell
python evaluate.py --base-model --split train --batch-size 32 --out-dir outputs/round3/diagnostics/train_base
python evaluate.py --adapter outputs/sft/final_adapter --split train --batch-size 32 --out-dir outputs/round3/diagnostics/train_round1_sft
python evaluate.py --adapter outputs/improve/full_sft_attention/sft/epoch_1 --split train --batch-size 32 --out-dir outputs/round3/diagnostics/train_round2_sft_e1
python evaluate.py --adapter outputs/improve/full_sft_attention/sft/epoch_3 --split train --batch-size 32 --out-dir outputs/round3/diagnostics/train_round2_sft_e3
python evaluate.py --adapter outputs/improve/full_sft_attention/final_adapter --split train --batch-size 32 --out-dir outputs/round3/diagnostics/train_round2_sft_e5
python evaluate.py --adapter outputs/improve/grpo_full_epoch3/final_adapter --split train --batch-size 32 --out-dir outputs/round3/diagnostics/train_round2_grpo
```
