# 第四轮：过程奖励的验证边界

**仅供研究，合规性未确认。** 实现见 [process_reward.py](../process_reward.py)。奖励使用来自供应训练表达式的、算术标签已核对的规范步骤序列，不搜索任意替代证明。只在从原题开始的连续匹配前缀上给过程分；第一次不匹配后停止，无关等式、跳步、优先级错误、重复原式和循环都不能带来新分。简化格式必须从原式开始，抄一次原式本身计零步。加空格、乘除符号的正常替换不改变评分，但拆开一个整数不能混过去。

对细分算式和混合 Hard，允许两条事先可验证的路线：规范十进制细分，或按同一原始运算顺序直接写每个原子等式。直接等式的加、乘可以交换**同一步的原有两个操作数**，减、除不能。按各自的必要步数归一化，取分较高的合法前缀；同样完整的长、短路线都得 1，不奖励长度。在 Stage C 评分前重新检查混合监督最佳 E3 的 18 道 `a*b-c` development 解答，固定细分模板只识别出 12 道完整过程，放宽到上述两条可验证路线后识别出 16 道；未拿这些留出样本训练模型。[逐题复查](../outputs/round4/reward_verification/mixed_hard_reward_grammar_check.csv)。

过程分范围 **0–1**，需要规范 `FINAL: <integer>` 和未被 token budget 截断。它有意不比较终值数字：过程全对但抄错终值，过程分可以是 1，结果分为 0。这是独立过程对照，不是对答对的替代。合成奖励为 **结果分 + 0.25 × 过程分**（本轮格式权重为 0；实现要求全部辅助权重之和严格小于 1）。因此错误终值的合成奖励永远低于任何正确终值。截断但恰好保留合法正确终行时，只保留原先的二元结果分，不授予过程分。

## 实际运行的反作弊样例

以下原式为 `37 + 24 * 13`，答案为 349。完整 38 个样例（22 个原始边界样例、两种研究格式各 8 个直接/细分路线样例）的逐字输出、截断标志和实测分值见 [reward_examples.csv](../outputs/round4/reward_verification/reward_examples.csv)；对应 [unit tests](../tests/test_process_reward.py) 全部通过。

| 序列情形 | Outcome | Process | Combined |
| --- | ---: | ---: | ---: |
| 两步都对，终值正确 | 1 | 1 | 1.25 |
| 第一步错误，终值碰巧正确 | 1 | 0 | 1.00 |
| 第一步正确，第二步错误，终值错误 | 0 | 0.5 | 0.125 |
| 第一步错误，后面碰巧写出正确第二步 | 1 | 0 | 1.00 |
| 重复同一个正确第一步，终值错误 | 0 | 0.5 | 0.125 |
| 两步都对但再重复一个等式 | 1 | 0.5 | 1.125 |
| 写多条无关的正确等式，终值正确 | 1 | 0 | 1.00 |
| 跳步、错优先级、原式循环或无意义等价变换 | 由终值评分 | 0，或仅已验证的前缀 | 不会凭重复加分 |
| 过程正确但抄错终值 | 0 | 1 | 0.25 |
| 终值正确但不用规定终行 | 0 | 0 | 0.00 |
| 真截断，无终行 | 0 | 0 | 0.00 |
| 真截断，文本恰好有完整正确终行 | 1 | 0 | 1.00 |

对 `14 * 19 - 79`：直接写 `14*19=266; 266-79=187` 或正确展开位值，过程分同为 1；换成 `19*14=266` 仍为 1。只写第二步、或先写无关等式再开始求解，是 0。正确第一步之后重复第一步或反向相减，只得已接通的 0.5。实测 CSV 同时保存两种监督格式下的结果。

原有训练 CSV 1,800 条对每个可验证表示逐条检查。简洁步骤、逐步化简、细分每种各有 1,800 条规范标签获得满过程分；混合格式 1,200 条获得满分，600 条 Easy 按设计只有终值、过程分为 0。见 [规范标签验证表](../outputs/round4/reward_verification/canonical_label_reward_checks.csv)。这检查了奖励和数据转换一致，不是模型准确率。

## 旧 SFT 的过程信号基准

不重跑旧模型，直接重评分第三轮保存的答题采样。T=1 / top-p=0.95、G=32、24 道留出 Hard 题：Outcome 有 16 个混合组，Process 及“所有终值均错但过程分不同”都是 **0 个**。这些模型输出的是终值，过程奖励不能凭空增加监督。见 [旧样本重评分](../outputs/round4/reward_verification/round3_archived_final_only_probe.csv)。

新的 `explore.py --process-style` 在给定 G 下分别报告 outcome / process / combined 的组内方差与有效组，输出所有错误组中有过程方差的数量及比例，并报告样本级 Pearson 相关。相关系数在分量恒定时留空；过程多样性不能代替终值准确率。规范验证能拦截这些示例，但不证明策略内部真的通过所写步骤算出答案，也不验证任意自然语言推理。

实际 GRPO 的续训记录可用 `summarize_round4_rollouts.py` 汇总。它把只用于测量的过程方差和 native optimizer 的**实际非零 advantage**明确区分；Outcome-only 可存在潜在过程信号但梯度不使用它。若旧日志未记录截断标志，只报告到达 length cap 的次数，而不把“长度恰好达到上限”误报成截断。每个类别保存日志顺序中最早的至多两组样本，避免挑选看起来最漂亮的推理。

## 复现

```powershell
python -m unittest discover -s tests -p test_process_reward.py -v
python -m tests.test_process_reward --examples
python explore.py --adapter <research-adapter> --out-dir <new-directory> --split development --group-sizes 4 8 16 32 --sampling 1.0:0.95 --process-style steps
python plot_explore.py --experiment <new-directory>
python summarize_round4_rollouts.py <grpo-run-dir-1> <grpo-run-dir-2> --out-dir outputs/round4/grpo_rollout_summary
```
