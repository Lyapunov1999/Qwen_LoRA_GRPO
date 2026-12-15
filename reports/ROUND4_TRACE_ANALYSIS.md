# 第四轮：模型输出的逐步错误定位

以下分析针对**实际生成的可见等式**，与只观察终值时对隐含计算过程的猜测不同。结构化监督和派生数据的规则许可尚未确认，所述权重与分数只用于研究。

## 怎样判定出错步骤

对简洁步骤和自然语言步骤，读取每条实际输出的数字、运算符与等式。算术核验与“是否用了原题操作数/上一行声称的中间值”分开：

1. 第一行必须从原表达式进行所需的第一项运算。合法交换加法或乘法操作数不算错误。再独立核验该行计算结果。
2. 对第二行同时检查它是否使用正确中间值，以及是否正确携带**模型自己第一行声称的值**。若第一行错而第二行忠实沿用且局部计算正确，错误起点记为第一行，而不是第二行。
3. 对末行另记录格式和抄写错误。缺行、额外无关步骤、无法解析，不归入具体运算错误。
4. 逐行化简使用严格可核验前缀；分解另查部分积是否来自预期的位值因子、累积求和是否使用模型已输出的值、第二个原题操作是否使用前一步值。可见的数学归因与严格前缀分列。例如能正确直接做两位数乘法的答案可通过数学检查，即便规范格式期望展开。

[逐条核验](../outputs/round4/diagnostics/results/visible_trace_predictions.csv)、[分形状组件统计](../outputs/round4/diagnostics/results/trace_component_summary.csv)、[错误分类计数](../outputs/round4/diagnostics/results/trace_error_counts.csv)。

## Steps C，第 2 epoch：组合改善，剩余错误在大乘法

seed 42 的 Steps C 在 120 道 development 题上答对 114 道；Hard 36/40。两个步骤的 56 条回答中，**56/56 的第二道等式局部运算正确，且用的是自己第一行的中间值**。其中 52/56 得到正确的第二步结果；恰好四道失败都由第一步两位数乘法错误开始，并被正确地传到后面。第一行算术错误同时出现在一道单步乘法和一道单步加法。没有把这些错误混为“格式没学会”或“没把值传下去”。

| 两步形状 | 完整题正确 | 第一行正确 | 第二行使用自己第一行的值 | 第二行得出正确的目标结果 |
| --- | ---: | ---: | ---: | ---: |
| `a+b*c` | 16/16 | 16/16 | 16/16 | 16/16 |
| `a*b-c` | 14/18 | 14/18 | 18/18 | 14/18 |
| `(a-b)*c` | 22/22 | 22/22 | 22/22 | 22/22 |

真实错误示例 `train_0055`：`26 * 86 - 32` 的正确中间乘积是 2236，正确终值为 2204。模型实际输出：

```text
26 * 86 = 2196
2196 - 32 = 2164
FINAL: 2164
```

第二行并非减法或抄写错误，而是对**错误的第一行**进行了正确减法。这与不显示算式时 Stage A 的诊断相符：大乘法本身仍是薄弱点；简单减法后接乘法是另一种、在本次明确步骤监督下已明显缓解的组合困难。只从这 120 道训练内留出题不能推断一般整数算法已学会。

## Mixed，第 3 epoch：在该留出分布上主要的余错已移到第二步

固定 seed 42、315 个更新，正式确认前选中的 Mixed SFT 在同一套 development 答对 **117/120，Hard 38/40**。大乘法后减法的 18 道题首个乘积均正确，17 道正确引用该乘积作为第二道题操作数；16 道整体正确。Hard 输出中实际出现的 60 道位值部分积等式和 30 道累加等式都局部算对，30 道累加也确实组合模型已经写过的部分积。

两个 Hard 失败展示了不同的余错机制：

| 题目（训练内留出） | 可见轨迹与故障 |
| --- | --- |
| `train_1581: 25*80-53`，应为 1947 | 第一步正确 `80*25=2000`，再无理由插入 `2*2000=4000`，最后算出 `4000-53=3947`。是求解链不再来自原题，而不是乘法结果没算出来。 |
| `train_1689: 11*98-86`，应为 992 | 正确写出 `90*11=990`、`8*11=88`、`990+88=1078`，再声称 `1078-86=1092`。正确转交乘积后发生第二步减法错误。 |

另一个错误是单步 `89*9` 输出 791，金标准为 801。这个小样本中，Mixed 比 Steps C e2 的大乘法更准，但两项实验也同时改变了 Easy 监督和训练长度，故不能把差异全归于分解。

严格的**字面规范格式**只判 12/18 条 `a*b-c` 为完整。更新后的过程验证器也接受可验证的直接运算路径，该组判为完整的升至 **16/18**，与独立数学检查一致。例如 `14*19=266; 266-79=187; FINAL:187` 对字面位值展开得 **0/4**，但在更新后的验证器是完整 **2/2**。全套 120 题中，有迹线的 80 题是 73 道字面完整、77 道通过过程验证器。允许直接合法路径修正了这里的覆盖限制，但不代表验证器能接受任意正确等价改写。

在同一 315 步、同一提示、同一 120 个题目的比较中，Mixed 对 final-answer-only 修正 **42** 道、退步 **0** 道，Hard 修正 30 道；两者尽管都处理了 5,040 个样本，实际训练输入 tokens 为 467,283 对 368,616，因此这是匹配样本及更新、而非完全匹配 token 的对照。对 Steps e3（454,248 tokens）是修正 4、退步 1，道数少，不宜把 Mixed 相对其它结构化监督的领先解读为稳定排序。

### 推理预算与准确率

同一 seed 42 的第 315 次优化后在 120 个 development 题测量。这里的生成长度不含被剔除的终止 token，`tokens/正确题` 用全部输出的 tokens 除以正确题数；不是只计算正确输出的平均长度。各条件均保持 128-token 上限，在这个对照均无截断。

| 监督 | 答对/120 | 平均 / 中位数 | P90 / P95 / P99 | Tokens/正确题 |
| --- | ---: | ---: | ---: | ---: |
| 同提示终值 | 75 | 5.66 / 6 | 6.10 / 7 / 7 | 9.05 |
| 简洁步骤 | 114 | 22.27 / 18 | 35 / 35 / 35 | 23.44 |
| 化简表达式 | 113 | 24.17 / 19 | 36 / 36 / 36 | 25.66 |
| 自然语言 | 113 | 29.60 / 23 | 45 / 45 / 45 | 31.43 |
| 全量位值分解 | 114 | 32.14 / 26.5 | 57.10 / 62 / 62 | 33.83 |
| Mixed（按难度选粒度） | 117 | 24.38 / 17 | 54 / 62 / 62 | 25.01 |

自然语言平均比简洁等式多 7.33 tokens，却没有多答对题；全量分解平均比 Mixed 多 7.76 tokens，在该步也未领先。更长的轨迹常来自本来更难的题，不能从长度桶与正确率的关联推论加长就会提分。见 [按长度桶及形状的准确率表](../outputs/round4/diagnostics/results/accuracy_by_structure.csv)和[各 checkpoint 训练量及长度](../outputs/round4/diagnostics/results/scored_checkpoints.csv)。

## 独立扰动：可迁移到同类新数字，但不是一般任意整数算法

从六种形状各取 8 道训练内留出题作基准，逐条生成同位数的替换数字、保持原义的括号显式化，以及可交换操作数的等价表达式。所有模型统一 CPU FP32、128-token greedy 预算。替换后字符串不出现在原训练 CSV；按 H 的实际训练迹线另排除 1 道完全重复的派生子问题，使所有比较共用 47 道新数字题。旧合规 GRPO 已在完整原训练集拟合，可能见过源题；其新数字输入同样没有出现在原训练 CSV。

| 模型 | 原题 → 新数字（47 对） | 原题 → 显式括号（48 对） | 原题 → 交换操作数（39 对） |
| --- | ---: | ---: | ---: |
| 旧终值 SFT 3 epochs | 27→26 | 28→26 | 19→17 |
| 同提示、315 步、仅终值监督 SFT | 27→26 | 28→27 | 19→17 |
| 历史可提交 GRPO | 30→28 | 31→26 | 22→19 |
| 仅原题的 Steps / C，210 步 | 44→42 | 45→44 | 36→35 |
| 仅原题的 Mixed，315 步 | 45→46 | 46→45 | 37→37 |
| 含派生子问题的 Steps / H，182 步 | 43→42 | 44→44 | 35→35 |
| 含派生子问题的 Steps / H，210 步 | 43→43 | 44→43 | 35→34 |

Mixed 不依赖原题的精确表达式字符串才得到高分；H 也迁移至同类新数字，但在此样本上没有超过 Mixed，且训练长度和监督形式不同，不能据此拆出“增加子问题”的独立因果贡献。参见 [配对对照及按形状分层](../outputs/round4/diagnostics/altered_number_battery/summary/perturbation_contrasts.csv)、[排除的派生训练输入](../outputs/round4/diagnostics/altered_number_battery/summary/excluded_derived_matches.csv)。这些是训练内结构的诊断，不是正式 validation，仅能支持指定形状与位数范围内的迁移证据。

进一步保持相同三个操作数，仅把组合改为训练集没有的 `a*b+c` 或 `(a+b)*c`，每种源两步结构 8 对，共 24 对。历史可提交 GRPO 由 7/24 到 2/24，同提示终值 SFT 由 5/24 到 2/24，Mixed 由 **23/24 到 17/24**，Steps C 由 **22/24 到 20/24**，H 的早停版本由 **21/24 到 21/24**，H 的 210 步版本由 21/24 到 20/24。这种变化在部分题目中也会增加中间结果位数，故不应解释成单纯替换运算符字符的因果效应。

Mixed 在这些变式上的 7 条失败都已经正确算完第一步，但错误选择、遗漏或分解了第二步。例如 `(96+15)*2` 正确得出 111，随后把它误作 10 与 11 分解得到 42；`53*99+45` 正确通过部分积得 5247，却未执行最后的 +45。这表明研究模型已改善同结构计算，**不等于对未见运算组合学会了稳定执行**。在严格匹配的 210 个 updates 下，Steps C 与 H 分别处理 3,360/3,351 个样本、302,832/293,760 个 tokens；H 在新数字上比 C 多答对 1 道，但括号和交换各少 1 道，运算组合扰动均为 20/24。H 早停的 21/24 优势在相同步数下消失；这些数据不能证明子问题增强的稳定增益。[交换运算组合的配对表](../outputs/round4/diagnostics/operator_shift_battery/summary/perturbation_contrasts.csv)。

## GRPO 80 步：可见计算能力没有随奖励目标一起提高

比较同一 Mixed SFT 起点，第 80 步 development 评估：

| 方法 | 终值正确 | 验证器通过全部过程 | 第一项运算正确 | 第二项局部运算正确 | 第二项用了自己前一步的值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed SFT 起点 | 117/120 | 77/80 | 79/80 | 54/56 | 55/56 |
| Outcome | 117/120 | 77/80 | 79/80 | 54/56 | 56/56 |
| Process | 117/120 | 77/80 | 79/80 | 54/56 | 56/56 |
| Combined | 116/120 | 76/80 | 79/80 | 53/56 | 55/56 |

两种单目标各修正一道、退步一道；Combined 一道修正、两道退步，正确性翻转均在 Hard。长度均值为 24.38（起点）、24.27（Outcome/Process）和 24.71 tokens（Combined）；均无格式失败或截断。即便个别输出更会复用自己的中间值，过程目标没有把它变成更多数学正确答案。该结论来自 dev 的固定步，不能替代三随机种子确认。

### 三 seed 锁定验证：Outcome GRPO 的小幅、同向净增益

| Seed | SFT overall | 80-step Outcome GRPO | SFT → GRPO Hard | 修正 / 退步 | 逐 seed 精确配对 p |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 98.00% | 98.33% | 97% → 98% | 2 / 1 | 1.000 |
| 123 | 95.67% | 98.00% | 90% → 97% | 8 / 1 | 0.039 |
| 777 | 97.00% | 97.67% | 97% → 97% | 3 / 1 | 0.625 |

整体跨 seed 平均为 96.89% → 98.00%（样本标准差 1.17 → 0.33 个百分点），每 seed 配对净变化平均 +1.11 ±1.07 个百分点。Hard 平均为 94.67% → 97.33%；seed 777 Hard 持平。三个整体方向一致但最大收益集中于 seed 123；是这项预设 SFT/80 步终值奖励方案的复现结果，不是对其它奖励、模型或分布的普遍结论。过程奖励没有从开发对照胜出，本轮没有进行三 seed 的正式过程奖励验证。

- **Seed 42**：三个翻转都是正确乘积之后的减法变化。比如修正 `78*97-68` 的结果 7508→7498，却将 `48*64-67` 的正确 3005 改错。
- **Seed 123**：八道修正均为 Hard。其中一类修正了乘法分解中的错误因子：`39*64-29` 原把个位项错误写成 `4*60=240`，GRPO 改成 `4*39=156`，因而给出正确的 2467。
- **Seed 777**：正净变化来自两道 Easy 单步减法，`62-50` 的终答由 2 改成 12，`64-44` 由 10 改成 20。Hard 恰好修正同一题 `78*97-68`，退步也恰是同一题 `48*64-67`。相同题目的跨 seed 重复翻转不能当作独立新增样本。

[三 seed 配对统计](../outputs/round4/confirmation.csv)、[逐题前后原始输出与错误归因](../outputs/round4/diagnostics/results/paired_trace_outcome_changes.csv)、[配对图](../outputs/round4/diagnostics/results/seed_paired_locked_validation.png)。结果全部是研究专用。

最高分的 SFT 和 GRPO 都是 seed 42。对这两个权重另外生成全部 1,800 条训练题：

| 模型 | 完整训练 overall | Train Easy / Medium / Hard | 锁定 validation overall | Validation Easy / Medium / Hard |
| --- | ---: | ---: | ---: | ---: |
| Mixed SFT | 1773/1800（98.50%） | 100% / 99.83% / 95.67% | 294/300（98.00%） | 99% / 98% / 97% |
| Mixed → Outcome GRPO | 1793/1800（99.61%） | 100% / 99.83% / 99.00% | 295/300（98.33%） | 99% / 98% / 98% |

训练集的 22 道修正与 2 道退步全部在 Hard；尤其 `a*b-c` 从训练 279/300 到 296/300，而 validation 从 47/50 到 48/50。拟合大幅改善，但不能由训练集的 +20 预测验证集也会多答对 20 道。见[同尺度的完整训练 vs 锁定 validation 图](../outputs/round4/diagnostics/results/full_train_vs_locked_validation.png)、[development / 训练样本 / 正式验证学习曲线（分面）](../outputs/round4/diagnostics/results/sft_accuracy_learning_curves.png)。

## 复现和使用

```powershell
$env:MPLCONFIGDIR = Join-Path (Get-Location) 'outputs/round4/.mpl'
$py = '.\.venv-312\Scripts\python.exe'
& $py audit_round4_results.py --runs-dir outputs/round4 --compare-run outputs/round3/sft_r8_dev --out-dir outputs/round4/diagnostics/results

$env:HF_HUB_CACHE = Join-Path (Get-Location) '.hf-cache'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$adapters = [ordered]@{
  final_e3 = 'outputs/round3/sft_r8_dev/sft/checkpoint-315'
  eligible_grpo = 'outputs/round3/formal_grpo_s42/best_adapter'
  prompt_matched_final_e3 = 'outputs/round4/sft_final_s42_dev/sft/checkpoint-315'
  steps_s210 = 'outputs/round4/sft_steps_s42_dev/sft/checkpoint-210'
  mixed_e3 = 'outputs/round4/sft_mixed_s42_dev/sft/checkpoint-315'
  subproblems_s182 = 'outputs/round4/sft_subproblems_s42_dev/sft/checkpoint-182'
  subproblems_s210 = 'outputs/round4/sft_subproblems_s42_dev/sft/checkpoint-210'
}
$allArgs = @()
$shiftArgs = @()
foreach ($item in $adapters.GetEnumerator()) {
  $option = @('--adapter', "$($item.Key)=$($item.Value)")
  $allArgs += $option
  if ($item.Key -ne 'final_e3') { $shiftArgs += $option }
}
$replay = 'outputs/round4_replay'
& $py audit_round4.py probe @allArgs --variants-only --per-shape 8 --device cpu --cpu-threads 2 --batch-size 16 --out-dir "$replay/altered_number_battery"
& $py audit_round4.py contrasts --probe-dir "$replay/altered_number_battery" --exclude-derived outputs/round4/sft_subproblems_s42_dev/sft/training_traces.json --out-dir "$replay/altered_number_battery/summary"
& $py audit_round4.py probe @shiftArgs --operator-shifts-only --per-shape 8 --device cpu --cpu-threads 2 --batch-size 16 --out-dir "$replay/operator_shift_battery"
& $py audit_round4.py contrasts --probe-dir "$replay/operator_shift_battery" --out-dir "$replay/operator_shift_battery/summary"
```

脚本把训练抽样、完整 fit、development 和正式 validation 分列，读取每个已有 checkpoint 的实际 optimizer step、处理样本数、token 数、时钟和显存。图中不同 split 独立显示。所有错误归因和长度分位数均来自逐题输出，而不是手录假设。
