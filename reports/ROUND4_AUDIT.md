# 第四轮 Stage A：监督、基础运算与组合瓶颈

## 当前监督是什么？

以第三轮最佳 SFT（seed 777）归档配置为准，使用固定 Qwen tokenizer 和实际安装的 TRL 0.22.2 的原生 dataset preprocessing 与 data collator 检查全部 **1,800** 条样本；这是第四轮实验开始前的监督，不是新增结构化数据的审查。

| 问题 | 观测结论 |
| --- | --- |
| 监督最终答案吗？ | 是。1,800/1,800 条 assistant 内容严格为 `FINAL: <原整数标签>`。另有 chat template 的 assistant 标头和结束等模板 token 参与 loss。 |
| 有显式中间步骤吗？ | 无。 |
| 显式教运算优先级吗？ | 无。多步表达式只出现在输入，标签不会说明先算哪部分。 |
| 有自然语言推理或结构化过程吗？ | 两者都没有。 |
| 要求在答案前展示计算过程吗？ | 无。prompt 要求计算并以指定格式结束，没有要求展示过程。 |
| SFT / GRPO 格式一致吗？ | 1,800/1,800 条原始 prompt 消息及生成前缀一致。SFT 拟合终答案字符串；GRPO 从同一 prompt 采样，并按严格末行解析后的正确性给 binary reward。不监督中间步。 |
| 模型只学了格式吗？ | **不是。** 格式被直接教会，单步乘法 validation 由 41/50 提高至 SFT 的 48/50，多步整体也由 4/150 到 33/150。但不能由终值推断它掌握了可迁移的计算过程。 |

没有 prompt 或 padding token 泄漏到答案 loss：0 个裸 prompt 前缀 token 被计分，6,960 个审计批内 PAD 全部为 `-100` 且不参与 attention。唯一附加的监督前缀是 tokenizer 的每条 3 个 assistant 标头 token，这些 token 在生成时已由模板预填。EOS 在 1,800/1,800 条监督中出现；最长完整输入/标签序列为 66 tokens，原 SFT 256-token 上限没有截断。显式 prompt 没有 system 消息；渲染后的 pinned Qwen chat template 注入了固定 system 文本。

六种表达式各取一条真实样本，逐条列出表达式、原答案、system/user/assistant 的完整渲染、实际 loss token IDs 及序列：[ROUND4_SFT_EXAMPLES.md](ROUND4_SFT_EXAMPLES.md)。[原生 collator JSON 审查](../outputs/round4/diagnostics/supervision/sft_supervision.json) 还包含完整输入 IDs、completion mask 与 collated labels。

## 数据结构与原始任务准确率

实际供应训练集有 900 条一步、900 条两步；正式 validation 各 150 条。三种两步结构分别为乘法优先的 `a + b*c`、同样先乘但运算顺序恰与从左到右相同的 `a*b - c`、括号令减法优先的 `(a-b)*c`。最大括号深度 1（train 300 / validation 50 条）；所有原始 train 和 validation 表达式没有除法、负数操作数、负的中间结果或负的答案；不得由这些数据声称模型具有一般除法或负数能力。

训练集有 600 次加法、900 次减法和 1,200 次乘法；validation 分别 100、150、200 次。按常见竖式的进位/借位特征统计，训练题 1,313 条涉及进位、455 条涉及借位，两者可重叠；validation 分别为 229、70 条。两位数乘两位数仅在 `a*b-c` 出现（300/50 条），所以正式数据上的大乘法、长中间结果和该组合类型互相混杂。两步训练题的中间结果位数分布为 1/2/3/4 位分别 99/501/54/246 条；对应 validation 9/91/10/40 条。

下表直接复用已保存的逐题预测。每个形状 train / validation 分别 300 / 50 条。Best SFT seed 777 和 best GRPO seed 42 **不是因果前后配对**，只是代表不同阶段最强归档。

| 形状 | 步骤 | Frozen Base train / val | Best SFT train / val | Best GRPO train / val |
| --- | ---: | ---: | ---: | ---: |
| `a+b` | 1 | 297 / 50 | 300 / 50 | 300 / 50 |
| `a-b` | 1 | 294 / 48 | 300 / 50 | 300 / 50 |
| `a*b` | 1 | 268 / 41 | 297 / 48 | 298 / 50 |
| `a+b*c` | 2 | 13 / 1 | 141 / 23 | 152 / 22 |
| `a*b-c` | 2 | 2 / 1 | 23 / 2 | 25 / 1 |
| `(a-b)*c` | 2 | 15 / 2 | 87 / 8 | 89 / 9 |
| **全部一步** | 1 | **859/900 / 139/150** | **897/900 / 148/150** | **898/900 / 150/150** |
| **全部两步** | 2 | **30/900 / 4/150** | **251/900 / 33/150** | **266/900 / 32/150** |

[完整逐题算术特征](../outputs/round4/diagnostics/archived/dataset_structure.csv)、[分布与正确率](../outputs/round4/diagnostics/archived/archived_accuracy_by_feature.csv)、[同类题内的进位、借位与位数对照](../outputs/round4/diagnostics/archived/archived_accuracy_within_shape.csv)。

## 组件探针：组合失败和基础失败同时存在

从固定的 train-derived development 按六种形状各抽 10 条。三个既有完整训练权重可能见过原题，故这里只做机制诊断。新数字组合、反向除法、算式交换和子运算**不进入任何训练集**，没有使用正式 validation/test 来构造这些探针。每个探针仍让模型本身自由生成（greedy、128-token 上限）。下面是独立提示下的能力，不能声称观察到原始回答的内部推理。

| 原题形状 | Base：第 1 步 / 给定正确中间值的第 2 步 / 完整题 | SFT | GRPO |
| --- | ---: | ---: | ---: |
| `a+b*c` | 10 / 9 / 1 | 10 / 9 / 5 | 10 / 9 / 7 |
| `a*b-c` | 6 / 6 / 0 | 6 / 5 / 2 | 6 / 8 / 3 |
| `(a-b)*c` | 10 / 9 / 1 | 10 / 9 / 0 | 10 / 9 / 0 |

每格的分母均为 10。重点证据：

- 给定严格相同的括号减法原题，GRPO 的两个孤立组件都正确但完整题失败达 **9/10**。优先级题同样有 **2/10**，因此不能把两步低分全部归咎于基础运算。归档终值预测不能继续区分“完全不知道先算”“知道顺序但没保留值”和“后续运算在上下文中算错”。
- 大乘法 `a*b-c` 的第 1 步孤立两位数乘两位数已失败 4/10；第 2 步给定正确三/四位乘积做减法依然失败（Base/SFT/GRPO 4/5/2 道）。两类基础能力均有缺口，其上再叠加组合问题。将乘法诊断拆成“乘整十”“乘个位”“用正确部分积做加法”，三种模型各为 **10/10、10/10、9/10**；这说明值得测试分解监督，不等于已会独立串接。
- 原始单步乘法反向构造的 **10 道精确整数除法**，Base/SFT/GRPO 为 6/10、10/10、10/10。这是 (ab÷b) 小样本迁移，不测通用除法，也不表明原训练集有除法。
- 对同 60 道探针，原题 → 新数字组合（训练 CSV 中无完全相同字符串）的正确数，Base 31→31、SFT 36→36、GRPO 40→33。GRPO 的交换乘法/加法操作数探针 29→26（49 对；3 道退步），显式分组 40→35（60 对；5 道退步）。SFT 显式分组 36→37。新组合同时改变具体难度，本结果不能单独识别记忆，但显示当前准确率未对符号重排和新数字保持稳定。

### 喂回模型自己算出的中间值

同一批 30 道两步题，取已保存的 GPU BF16 第一步答案，只在 **CPU FP32** 重跑第二问；裸写该数字与将同一个数字加括号使用**相同的数学目标**，二者均用相同 CPU 精度。正确率分为“对自己实际收到的数字算对”和“最后正好得到原整题金标准答案”。

| CPU 第二问 | Frozen Base | Best SFT | Best GRPO |
| --- | ---: | ---: | ---: |
| 裸写中间数字，第二步局部正确 | 26/30 | 26/30 | 25/30 |
| 同一数字外加括号，第二步局部正确 | 24/30 | 18/30 | 18/30 |
| `a*b-c` 的裸写第二步局部正确 | 8/10 | 7/10 | 7/10 |
| `a*b-c` 的同值括号版本局部正确 | 5/10 | 0/10 | 0/10 |
| `(a-b)*c` 裸写两问串接最终达到原整题金标准 | 9/10 | 9/10 | 9/10 |

最后一行对照原题自由生成仅 1/10、0/10、0/10；外部提供计算阶段可以挽救多题，是组合困难的更强证据。括号格式差异是受控行为差异而非数学目标变化，有必要在后续算法泛化验证中考虑。GPU 原探针和 CPU 串接不能视为精度完全匹配的正式前后对照；两次生成及其诊断标注仅用于研究，**不用于最终提交推理**。[CPU 统一操作数格式的逐题档案](../outputs/round4/diagnostics/component_probes_standardized/)。

## Medium / Hard 错误分类

归档获选 GRPO 在正式 validation 的 Medium 28 个失败全部来自复合 `a+b*c`；Hard 90 个失败分为 `a*b-c` 49 个与 `(a-b)*c` 41 个。均不匹配可观察的部分运算/替代分组签名，不是格式或截断。不允许将终值差异直接判成某种步骤错误。训练集上有 3 个错误恰匹配只算部分操作，仍仅为数值签名，不能证明内部轨迹。

逐题证据与分类：[archived_medium_hard_errors.csv](../outputs/round4/diagnostics/archived/archived_medium_hard_errors.csv)、[汇总](../outputs/round4/diagnostics/archived/archived_error_counts.csv)；三种模型的探针原始 completion、分组、逐题配对均在 [component_probes/](../outputs/round4/diagnostics/component_probes/)。

## 复现

```powershell
$py = '.\.venv-312\Scripts\python.exe'
$env:HF_HUB_CACHE = Join-Path (Get-Location) '.hf-cache'
$env:HF_HUB_OFFLINE = '1'
$tokenizer = '.hf-cache/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775'
& $py diagnose.py supervision --examples-by-shape --config outputs/round3/formal_sft_s777/resolved_config.yaml --tokenizer $tokenizer --out-dir outputs/round4_replay/supervision
& $py audit_round4.py profiles --out-dir outputs/round4_replay/archived
& $py audit_round4.py probe --include-base --adapter sft=outputs/round3/formal_sft_s777/final_adapter --adapter grpo=outputs/round3/formal_grpo_s42/best_adapter --paired-operand-format --out-dir outputs/round4_replay/component_probes --device cuda
& $py audit_round4.py probe --include-base --adapter sft=outputs/round3/formal_sft_s777/final_adapter --adapter grpo=outputs/round3/formal_grpo_s42/best_adapter --chain-from outputs/round4/diagnostics/component_probes --paired-operand-format --device cpu --cpu-threads 2 --batch-size 12 --out-dir outputs/round4_replay/component_probes_standardized
```
