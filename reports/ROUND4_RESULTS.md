# 第四轮：模型是否学会计算过程

**研究结果：分难度的结构化 SFT 在正式 validation 上三 seed 平均 96.89%；接上 Outcome GRPO 后平均 98.00%，最佳 98.33%（Hard 98%，Hard 训练准确率 99%）。** 提升主要来自 SFT 监督，不是过程奖励。新监督的竞赛许可未获确认，本轮不产生新的合规提交。

## 竞赛边界

本轮在本地资料、项目文档、GitHub 源地址及公开 Kaggle 索引中没有找到可与这份 1,800/300/600 道算术数据匹配的官方规则或 starter notebook。没有用其他 Kaggle 比赛的规则代替本项目的规则。自动中间步骤、派生子题、确定性过程标注、结构化目标、过程奖励和新的训练组织方式全部标为 **research-only，竞赛合规性未确认**。这些模型不会进入提交程序，也不会用来初始化非研究运行。本轮不会改变第三轮最佳合规权重或提交文件。

研究训练沿用项目规定的 Qwen2.5-0.5B-Instruct revision、冻结 base、Q/V rank 8 / α 16（实际 540,672 个可训练 LoRA 参数）及终行 `FINAL: <integer>`。单次模型生成评估最多 128 个新增 token；GRPO rollout 延续 64 个。没有 validation/test 标签参与训练、没有外部数据，也没有在模型预测中调用算术程序替模型计算。确定性代码只出现在离线诊断、研究训练标签、以及研究训练奖励中。

## A：原始监督与能力缺口

- [原始真实样本、完整聊天文本、实际 loss token](ROUND4_SFT_EXAMPLES.md)：当前 SFT 只提供最终答案（外加原生模板的 assistant 边界与 EOS），没有计算步骤、显式优先级规则、自然语言推理或算式改写。Prompt 并不要求输出任何可验的计算过程。原始 GRPO 采用相同对话提示和终行格式，原二元主要奖励只检查终值。原始训练能教会格式和不少基础运算，但不能直接监督中间状态。
- [基线能力、结构和错误审查](ROUND4_AUDIT.md)：用保存的 Frozen Base、最佳 SFT、最佳 GRPO 比较，配合独立的子运算、oracle 中间结果和换数探针。历史 GRPO 在正式验证的单步题答对 150/150，多步只有 32/150。正式数据不含除法，除法探针只能作为单独能力诊断。
- 原始终值看不出错误的具体环节。对保持相同来源的子问题，拆开能做、合起来做错，与乘法或大数减法本身不稳定是不同问题；详细分母、局限和格式敏感性在诊断报告中分别给出。

## B：研究监督和长度

安全解析器只处理整数、括号和有限算术运算符，遵守优先级，使用精确有理数，不执行字符串作为代码。每条 trace 的中间状态有数学一致性检查，且终值必须与供应训练原标签一致。构造实际训练数据前先排除内部 development；派生模式再排除与原始题相同的表达式并去重。任何验证失败在运行目录中留原因，实验失败而不是静默继续。

全部 1,800 条原题的六种监督均通过验证，含去重子题共核验 12,100 个目标，无 128-token 生成预算或 256-token SFT 序列超限。下表的长度是精确 Qwen chat suffix，包含 EOS；不是模型实际生成长度。

| 监督 | 均值 | 中位数 | P90 | P95 | P99 | 最大 | Hard 均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 终值 | 6.63 | 7 | 8 | 8 | 8 | 8 | 7.14 |
| 简洁等式 | 23.60 | 21 | 36 | 36 | 36 | 36 | 31.38 |
| 表达式化简 | 25.52 | 24 | 37 | 37 | 37 | 37 | 34.08 |
| 自然语言加等式 | 31.10 | 28.5 | 46 | 46 | 46 | 46 | 41.38 |
| 位值分解 | 32.96 | 26 | 61 | 63 | 63 | 63 | 50.32 |
| 分难度混合 | 26.19 | 20.5 | 61 | 63 | 63 | 63 | 50.32 |

最长参照有 63 个 token，因此细粒度分解在 64-token GRPO rollout 中仅剩 1 个 token 的缓冲；贪心评估与 rollout 的实际截断率分别测量。详见[带量化分位的完整审计](../outputs/round4/supervision_audit/supervision_audit.json)和[经验证的逐题 targets](../outputs/round4/supervision_audit/verified_targets.jsonl)。

### 同提示词、同 optimizer-step 对照

固定 seed 42、120 道内部 development（Hard 40 道）。A 是已有第 315 步，原 prompt + 原终值目标；B 改用其它研究组共用的提示词，但训练仍只监督终值。C–G 共用该提示词，仅改变目标。以下 315-step 原题各组都实际消费了 5,040 个样本，因此不把目标更长等同于样本更多。

| 方法 | 步 315 overall / Hard | 最好 overall / Hard（步） | 处理训练 tokens | 实际平均生成 tokens（步 315） |
| --- | ---: | ---: | ---: | ---: |
| A 原始监督 | 61.67% / 17.50% | 63.33% / 20.00%（210，在同 315 步窗口） | 313,176 | 5.66 |
| B 同提示词终值 | 62.50% / 20.00% | 62.50% / 20.00%（315） | 368,616 | 5.66 |
| C 简洁等式 | 95.00% / 87.50% | 95.00% / 90.00%（210） | 454,248 | 22.27 |
| D 表达式化简 | 94.17% / 85.00% | 95.00% / 90.00%（210） | 463,923 | 24.17 |
| E 自然语言加等式 | 94.17% / 85.00% | 94.17% / 85.00%（315） | 492,108 | 29.60 |
| F 位值分解 | 95.00% / 92.50% | 95.00% / 92.50%（315） | 501,210 | 32.14 |
| G 分难度混合 | **97.50% / 95.00%** | **97.50% / 95.00%（315）** | 467,283 | 24.38 |

B 与 G 同 optimizer steps 时，G 修正 42 道且没有退步（总体 +35 个百分点），Hard 修正 30 道且没有退步（+75 个百分点），训练 token 约增加 26.8%。不过 C 在第 105 步只处理 151,416 tokens 已达 93.33%，仍超过 B 第 315 步 368,616 tokens 后的 62.50%；仅以训练量或提示词解释不足。监督信息和实际训练 token 并未完全分离，也不是同 GPU 时间比较。步骤 C 与化简 D 的最佳整体相同，C 生成更短。自然语言 E 更长，未超过短数学目标。统一位值 F 与 C 的最高整体并列，F 的最高分 checkpoint 多答对 1 道 Hard；分难度 G 同时保留 Easy 的短输出和 Hard 位值支持，给出了最高 held-out 分数。

C 的第 210 步在 56 个两步问题上全部正确建立了第二步，并一致使用自己生成的中间值；4 个错题都在 `a*b-c`，先把乘积算错，随后对错误中间值正确做减法。例如 `26*86` 生成 2196 而非 2236，再正确算出 `2196−32=2164`。这比从原来的终值倒推错误环节更有证据：监督改善了组合与信息传递，仍不保证第一步的大数计算。

混合监督在同一 development 的 18 道 `a*b-c` 上算对全部 18 个初始乘积，最后答对 16 道。两个剩余错例是正确得到 2000 后插入无关的 `2*2000=4000`、以及正确得到 1078 后把 `1078−86` 算成 1092。机制上，位值训练把这批错题的瓶颈从乘法转移到了后续状态控制和大数减法；不能外推到所有数字长度。

H（C 加原子子题）在 1,680 道 fit 原题之外保留了 1,223 道唯一派生题，排除了 465 次与供应原题相同或重复的派生。第 182 步达到 96.67% / Hard 92.50%，但和 C 在共同第 210 步比较仅为 95.83% 对 95.00%，Hard 都是 90.00%；到第 315 步 H 为 94.17% / 85.00%，低于 C。H 在第 315 步实际处理了 5,031 个样本和 441,285 tokens（C 为 5,040 和 454,248）。这表明有早期样本效率信号，不足以证明在相同更新预算下有稳定的组合泛化增益。

按步骤数排序的 curriculum 用与 G 相同的原题和混合目标，每轮先单步后两步，固定真实顺序而不是交给随机 sampler。它在 105/210/315 步的 overall 是 39.17% / 71.67% / 95.00%，第 315 步 Hard 85.00%，落后均匀混合的 97.50% / 95.00%。这种硬分阶段顺序在本对照中不如打散混合，不能泛化为所有 curriculum 都无效。

### 独立换数与等价表述

独立 CPU FP32 探针使用同一批 48 道 development 来源题目，换数后排除一条与派生训练数据完全匹配的表达式。其余 47 条中，原始答案监督同预算 checkpoint 答对 26 条，历史最佳合规 GRPO 答对 28 条，混合 e3 答对 **46 条**。混合模型的可交换子集换序前后同为 37/39；显式补括号为 45/48，对应原题 46/48。数字组合并非训练题的精确重放，支持在已测结构内的迁移；没有证据说模型已学会任意长度或任意算术程序，也不能把这些分数与正式 validation 混报。

改变运算符组合而保持操作数的 24 对更严格诊断，在 `a*b+c`、`(a+b)*c` 等未训练组合上，mixed 从同组原式 23/24 降至 17/24；答案监督为 5→2，历史 GRPO 为 7→2。一个真实错误是正确算出 `96+15=111`，随后为乘 2 将 111 错误拆成 10+11；另一个是 `53*99+45` 正确算出 5247 后漏掉加 45。有效迁移与仍依赖题型的第二步计划可以同时存在。

和不添加子题的 C 对照，匹配 210 optimizer steps 的 H 在换数题为 43/47 vs 42/47，在换序为 34/39 vs 35/39、加括号为 43/48 vs 44/48、换运算组合均为 20/24。H 的早期快照 182 步在更换运算组合时达到 21/24，但优势没有在匹配步数下维持。不能把 H 相比答案监督的明显改进归因于子题增量，因为 C 的结构化目标已经解释了大部分差异。

## C：过程奖励与防投机

Outcome 保留原终值奖励。Process 只奖励从题面开始的连续、相关、已验证的步骤，不因附加无关等式、重复或错误后续获得新信用；截断或无有效终行不获过程分。它刻意只接受可审计的解法：位值分解和混合 Hard 也允许逐个完成相同原始原子运算的简短等式路径，因此不会仅因更长而多得分；没有声称能验证全部等价改写。Combined = outcome + 0.25 × process，格式权重为 0，故任何错误答案的 combined 严格小于正确答案。单独过程目标有意不检查最终复制的整数是否等于算出的整数，这使可验证进展与答案终值分开，也暴露了优化过程-only 的风险。

细节和实际逐项分数见[过程奖励防投机测试](ROUND4_REWARD_TESTS.md)。实验的最终判断仍依据模型自由生成的算术准确率，而不是校验器得分。

选择 mixed e3 的 18 道开发集 `a*b-c` 自由生成输出作校验器校准：若只接受标准位值轨迹，完全过程分命中 12/18；允许同一原子运算的短路径和加/乘的正确交换后为 16/18。交换减法、跳过原始操作或插入不相关等式不会得到完整过程分。所有后续 GRPO reward arms 使用同一版校验器。

### 固定采样探针，Hard 12 道

T=1.0、top-p=0.95、64-token 上限；各 K 取同一 32 次采样的前缀。Pass@1 栏是单次成功率的样本均值（使用全部 G=32 completions），不是贪心准确率。Stand-alone greedy 依然用 128-token 上限。

| 方式 | Greedy | Sampled p | Pass@4 / @8 / @16 / @32 | 每题生成 tokens 均值 / P95 | 含失败样本的 tokens / 正确 completion |
| --- | ---: | ---: | ---: | ---: | ---: |
| 同提示词终值 | 1/12 | 10.68% | 3/12 / 3/12 / 5/12 / 6/12 | 6.05 / 7 | 66.02 |
| 简洁等式 | 12/12 | 99.48% | 12/12 / 12/12 / 12/12 / 12/12 | 29.33 / 35 | 30.49 |
| 化简 | 12/12 | 98.96% | 12/12 / 12/12 / 12/12 / 12/12 | 32.58 / 36 | 33.94 |
| 自然语言 | 12/12 | 100% | 12/12 / 12/12 / 12/12 / 12/12 | 39.33 / 45 | 40.33 |
| 混合 | 12/12 | 100% | 12/12 / 12/12 / 12/12 / 12/12 | 46.00 / 62 | 47.00 |

这些 Hard 样本中没有截断。终值组中 6/12 个全错、6/12 个存在 outcome 方差；简洁等式和化简各只有 1/12 个 mixed group，过程和 outcome 在这批样本中几乎完全相关。混合模型的 12 个 Hard 组全部正确，Outcome / Process / Combined 的组内方差都为零；这不是“过程奖励失败”，而是此固定小样本已经饱和。是否仍有真实可学信号，应以训练期间的 fresh on-policy rollouts 和最终准确率另外验证。[逐 K/难度原始数据](../outputs/round4/sampling/mixed/summary.csv)及[过程奖励方差图](../outputs/round4/sampling/mixed/process_rewards.png)。

## D：实际 GRPO 对照

匹配 80 optimizer steps、4 groups/step、8 completions/group、相同温度、学习率和 scheduler。混合三组的起点为相同的 mixed E3 SFT（97.50%，Hard 95.00%）；终值控制用同提示词的 B E3（62.50%，Hard 20.00%）。分开记录实际 tokens，而不把答案长度完全不同的组说成等计算量。

| 80 步目标 | Dev overall / Hard | 改对 / 改错 | 生成 tokens | 有非零 advantage 组 / 320 | 全错组 / 其中存在过程方差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 终值 SFT → Outcome | 62.50% / 20.00% | 1 / 1 | 16,922 | 71 | 74 / 未定义 |
| 混合 SFT → Outcome | 97.50% / 95.00% | 1 / 1 | 62,455 | 10 | 1 / 0 |
| 混合 SFT → Process | 97.50% / 95.00% | 1 / 1 | 62,326 | 10 | 0 / 0 |
| 混合 SFT → Combined | 96.67% / 92.50% | 1 / 2 | 62,350 | 10 | 0 / 0 |

真实 rollouts 中，三组混合监督的 outcome、process、combined 各只存在 **10/320** 个混合奖励组，非零 advantage 并未增加。平均组内方差（Outcome / Process / Combined）：Outcome arm 0.00530 / 0.00238 / 0.00703；Process arm 0.00569 / 0.00244 / 0.00751；Combined arm 0.00547 / 0.00242 / 0.00725。合成奖励数值方差更大不代表新增有效组。按 Hard 单独计算，终值与过程的相关系数约 0.885–0.891；Easy 最终答案多正确但 mixed 没有显式步骤，因此不把跨难度的聚合相关系数解释为 Hard 上的相关。

三组 mixed Hard rollout 中，各有 21–24 个终值错误但仍得到部分过程分的 completion，证明二者有时不等价；这些样本没有构造出额外的全错且有差异的组。64-token cap 下，三组共 2,280 个 Hard rollout completions，截断 4 个；每个 arm 按全部 2,560 completions 分别截断 1、2、1 个（Outcome / Process / Combined）。这轮主要限制是强 SFT 起点的信号饱和，而不是已见到可重复的过程奖励收益。

逐步核对同一批 development 输出也不支持新算术能力：需要过程的 80 道题中，完整可验轨迹对 SFT 起点、Outcome、Process 都是 77/80，Combined 是 76/80；第一步均为 79/80。56 道两步题的第二步局部正确，前三者都是 54/56，Combined 是 53/56。Outcome 和 Process 使使用自己中间结果从 55/56 变为 56/56，却没有提高第二步计算准确率。

实际逐组方差、非零 advantage、长度分桶和反例：[native rollout 汇总](../outputs/round4/diagnostics/grpo_dev_rollouts/summary.csv)、[逐组](../outputs/round4/diagnostics/grpo_dev_rollouts/groups.csv)、[代表组](../outputs/round4/diagnostics/grpo_dev_rollouts/representative_groups.json)。按第 80 步 development 整体、再 Hard、再简单目标优先的决定，锁定 **mixed E3 + binary Outcome 80 steps**，对 42、123、777 完成正式研究验证。没有用正式 validation 选择 objective。

## E：三个 seed 的正式验证（research only）

每个 seed 都用完整的原始 1,800 道训练题，固定 mixed SFT 三轮，再接 Outcome GRPO 80 步。评估终点在训练前锁定，完整状态仍正常保存。每个 seed 的 GRPO 前后对照用同一批 300 道题，非同一种子的差异不是配对。

| Seed | SFT overall（Easy / Medium / Hard） | GRPO overall（Easy / Medium / Hard） | 修正 / 退步 | 净变化 |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 98.00%（99 / 98 / 97%） | **98.33%**（99 / 98 / 98%） | 2 / 1 | +0.33 pp |
| 123 | 95.67%（100 / 97 / 90%） | 98.00%（100 / 97 / 97%） | 8 / 1 | +2.33 pp |
| 777 | 97.00%（97 / 97 / 97%） | 97.67%（99 / 97 / 97%） | 3 / 1 | +0.67 pp |
| **平均 ± 样本 SD** | **96.89% ± 1.17 pp** | **98.00% ± 0.33 pp** | — | **+1.11 ± 1.07 pp** |

Hard 平均由 94.67% 提升到 97.33%。在这三个固定 seed 上，**Outcome GRPO 的总体变化都为正**，比第三轮更有重复证据；幅度仍小、受一个有更多改进空间的 seed 影响，不能宣称广泛稳定或归功于过程奖励。三个 seed 的双侧精确配对 p 值分别为 1.000、0.0391、0.625（按 seed 展示，不把重复评估的题视为独立）。seed 42 的 3 个得失都是正确乘积之后的减法变化；seed 123 修正部分不相关位值等式和局部计算，但也新增一次第二步减法错误。详见[逐 seed 配对表](../outputs/round4/confirmation.csv)。

全量确认的 native binary rollouts 合计 960 组，只有 36 个非零 advantage（3.75%）。唯一全错组仍无过程方差；即使把过程、合成分数作为零权重通道离线读取，也没有多于 Outcome 的 informative groups。此结论仅限所测的高正确率起点，不否定低正确率且能生成有意义前缀的任务中使用过程奖励。

本轮研究最好是 seed 42 的 SFT **98.00%** 和 GRPO **98.33%**。它们均使用未获规则明确许可的训练监督，**不能作为竞赛成绩**。目前保留的符合项目已知规则的最好模型仍是第三轮 **60.67%**；没有生成新的提交 CSV，也没有上传 Kaggle。

seed 42 的完整 1,800 题拟合：SFT **98.50%**，Hard **574/600（95.67%）**；GRPO **99.61%**，Hard **594/600（99.00%）**。逐题比较是改对 22、改错 2，全部发生在 Hard。与旧获选权重的 Hard 训练 114/600、validation 10/100 相比，这不只是泛化差异。两个新模型在全训练集与正式验证均无格式失败或截断；训练集真实贪心 completion 长度平均约 25.2，P95/P99 均为 62。

## 交付与剩余瓶颈

本轮最强的证据是：明确教模型选择运算、生成中间值并使用该值，远强于同提示词的终值监督。位值分解降低了大乘法错误；自然语言前缀未胜过更短的算式；增加子题和将题目按步骤数硬分阶段未得到稳健额外收益。新数字组合有迁移，但新运算组合仍会使模型遗漏步骤或错误分解较长中间值。若继续研究，优先在独立操作组合切分上比较中间值长度与进/借位能力；过程奖励值得在有足够全错组和可信前缀的起点复试，而不是从已经饱和的策略继续加算力。

- [完整实验表（93 条 checkpoint 记录）](../outputs/round4/experiment_results.csv)、[按运算结构与步骤数准确率](../outputs/round4/diagnostics/results/accuracy_by_structure.csv)、[真实逐题轨迹定位](ROUND4_TRACE_ANALYSIS.md)、[逐题得失及前后 completion](../outputs/round4/diagnostics/results/paired_trace_outcome_changes.csv)。
- 图：[SFT 训练 / development 随预算曲线](../outputs/round4/diagnostics/results/sft_accuracy_learning_curves.png)、[最佳模型全训练与正式验证](../outputs/round4/diagnostics/results/full_train_vs_locked_validation.png)、[三个 seed 配对](../outputs/round4/diagnostics/results/seed_paired_locked_validation.png)、[Pass@K](../outputs/round4/sampling/mixed/exploration.png)、[GRPO 原生奖励曲线](../outputs/round4/diagnostics/grpo_dev_reward_curves.png)。
- 权重：[最佳研究 SFT](../outputs/round4/formal_sft_mixed_s42/final_adapter)、[最佳研究 GRPO](../outputs/round4/formal_grpo_binary_s42/final_adapter)、[GRPO 80 步完整续训状态](../outputs/round4/formal_grpo_binary_s42/grpo/checkpoint-80)、[保留的第三轮合规权重](../outputs/round3/formal_grpo_s42/best_adapter)。
- 本地回归：16 项单元测试通过，包括数学 trace、过程奖励反投机和 research-only 提交限制。第三轮适配器与提交 CSV 的 SHA-256 和[原校验记录](../outputs/round3/submission_verification.json)一致。

## 复现

先按 [README](../README.md) 准备项目环境和钉住的模型缓存。在仓库根目录运行，使用新名字所以不覆盖已存的权重。下面是 Windows PowerShell 命令；每次原始 YAML、实际 Trainer 配置、模型 revision、随机 seed、权重和完整 checkpoint 都随运行保存。基线诊断命令见[阶段 A 诊断](ROUND4_AUDIT.md)。

```powershell
$env:HF_HUB_CACHE = Join-Path (Get-Location) '.hf-cache'
$env:HF_HUB_OFFLINE = '1'
$py = '.\.venv-312\Scripts\python.exe'
$out = 'outputs/round4'
$snapshot = '.hf-cache/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775'

& $py -m unittest discover -s tests -v
& $py audit_supervision.py --tokenizer $snapshot --out-dir "$out/replay_supervision_audit"
foreach ($style in 'final','steps','simplify','natural','decompose','mixed') {
    & $py run_round4.py "replay_sft_$style" --stage sft --supervision $style
    if ($LASTEXITCODE) { throw "SFT failed: $style" }
}
& $py run_round4.py replay_h --stage sft --supervision steps --derived --max-steps 315
& $py run_round4.py replay_curriculum --stage sft --supervision mixed --steps-ascending
foreach ($style in 'final','steps','simplify','natural','mixed') {
    $verifier = if ($style -in @('steps','simplify','mixed')) { @('--process-style', $style) } else { @() }
    & $py explore.py --adapter "$out/replay_sft_$style/best_adapter" --out-dir "$out/replay_sampling/$style" --split development --per-difficulty 12 --group-sizes 4 8 16 32 --sampling 1.0:0.95 --batch-size 4 --max-new-tokens 64 @verifier
    if ($LASTEXITCODE) { throw "Probe failed: $style" }
    & $py plot_explore.py --experiment "$out/replay_sampling/$style"
}
& $py run_round4.py replay_grpo_answer_only --stage grpo --warm "$out/replay_sft_final/sft/checkpoint-315" --reward binary --max-steps 80
foreach ($reward in 'binary','process','combined') {
    & $py run_round4.py "replay_grpo_$reward" --stage grpo --warm "$out/replay_sft_mixed/sft/checkpoint-315" --reward $reward --max-steps 80
    if ($LASTEXITCODE) { throw "GRPO failed: $reward" }
}

$plan = Get-Content "$out/confirmation_plan.json" -Raw | ConvertFrom-Json
foreach ($seed in $plan.seeds) {
    & $py run_round4.py "replay_full_sft_s$seed" --stage sft --supervision $plan.style --epochs $plan.sft_epochs --seed $seed --full
    if ($LASTEXITCODE) { throw "Full SFT failed: $seed" }
    & $py run_round4.py "replay_full_grpo_s$seed" --stage grpo --warm "$out/replay_full_sft_s$seed/final_adapter" --reward $plan.grpo_objective --max-steps $plan.grpo_steps --seed $seed --full
    if ($LASTEXITCODE) { throw "Full GRPO failed: $seed" }
}
$formal = Get-Content "$out/confirmation_summary.json" -Raw | ConvertFrom-Json
foreach ($winner in @($formal.best_research_sft, $formal.best_research_grpo)) {
    & $py evaluate.py --adapter "$out/$winner/final_adapter" --split train --batch-size 48 --out-dir "$out/$winner/replay_training_full"
}
$runs = Get-ChildItem $out -Directory | Where-Object { Test-Path "$($_.FullName)/metadata.json" }
& $py compare_runs.py @($runs.FullName) --output "$out/replay_experiment_results.csv"
$grpo = $runs | Where-Object { Test-Path "$($_.FullName)/grpo/rollouts.jsonl" }
& $py summarize_round4_rollouts.py @($grpo.FullName) --out-dir "$out/replay_rollout_summary"
& $py audit_round4_results.py --runs-dir $out --compare-run outputs/round3/sft_r8_dev --out-dir "$out/replay_trace_results"
```
