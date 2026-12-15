# Why the original GRPO runs did not improve greedy accuracy

This is a retrospective of the original full runs, before any diagnostic probe or new training. All comparisons use the same 300 validation questions (100 per difficulty), prompt, parser, frozen model revision, BF16 precision, and one greedy completion per question. No test predictions or additional training data were used in this analysis.

**The trainer did update the adapters.** The evidence instead points to three constraints: only 12–13% of the historical rollout groups had any relative reward signal, sampled and greedy answers were very short, and warm-start GRPO applied its KL penalty against the *frozen base*, not the SFT policy. Format and the generation cap were not limiting greedy accuracy. The largest unresolved skill gap was two-step arithmetic on hard questions. The archives are sufficient to rank these hypotheses, not to prove which intervention will work.

## Matched validation checkpoints

| Checkpoint | Exact match | Easy | Medium | Hard | Valid format | Mean new tokens |
|---|---:|---:|---:|---:|---:|---:|
| Frozen Qwen | 143/300 (47.67%) | 98 | 42 | 3 | 300/300 | 5.680 |
| Rank-8 GRPO alone | 143/300 (47.67%) | 98 | 42 | 3 | 300/300 | 5.687 |
| SFT-only / sequential intermediate SFT¹ | 159/300 (53.00%) | 99 | 57 | 3 | 300/300 | 5.687 |
| SFT → GRPO | 159/300 (53.00%) | 99 | 57 | 3 | 300/300 | 5.680 |
| Rank-4 GRPO, four attention projections | 143/300 (47.67%) | 98 | 42 | 3 | 300/300 | 5.690 |

¹ The standalone SFT run and the sequential run's intermediate SFT checkpoint had identical adapter tensors and identical completions. Every greedy completion across all six saved validation outputs was a standalone `FINAL: …` line of 4–7 new tokens. No greedy result approached the 128-token cap.

| Comparison (paired by validation ID) | Changed completion | Wrong → right | Right → wrong | Δ accuracy | Exact paired p² |
|---|---:|---:|---:|---:|---:|
| Frozen base → rank-8 GRPO | 24 | 0 | 0 | 0.00 pp | — |
| Frozen base → SFT | 140 | 17 | 1 | +5.33 pp | 0.000145 |
| Intermediate SFT → its own GRPO | 30 | 1 | 1 | 0.00 pp | 1.0 |
| Rank-8 GRPO → rank-4 GRPO | 16 | 0 | 0 | 0.00 pp | — |

² Two-sided exact binomial test on discordant correctness pairs (exact McNemar test); no test is informative when there are zero discordant pairs. These are paired descriptive comparisons of a fixed split, not estimates of training-seed variance. In warm GRPO both correctness flips were medium; all 17 hard changes were wrong-to-wrong. The cold GRPO rank-8 changes were seven medium wrong-to-wrong and 17 hard wrong-to-wrong.

## What the historical rollouts show

Each GRPO run used 450 optimizer steps, one fresh 16-completion rollout per step, four samples per question, one policy update per rollout, temperature 0.9, top-p 1.0, a 64-token completion cap, group reward scaling, peak configured LR `5e-6`, and `beta=0.04`. That gives 1,800 groups and 7,200 completions per run. The ranks both used 540,672 trainable adapter parameters. Values below weight each logged window by the number of optimizer steps it covers (thus also by its number of rollouts).

| Historical GRPO run | Correct samples | Valid format | Equal-reward groups | Mean reward | Mean within-group reward SD | Mean sampled tokens | No EOS | Logged entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rank-8 cold | 3,494/7,200 (48.53%) | 97.79% | 1,592/1,800 (88.44%) | 0.53454 | 0.03411 | 6.830 | 3/7,200 | 0.25588 |
| Rank-8 after SFT | 3,873/7,200 (53.79%) | 99.51% | 1,575/1,800 (87.50%) | 0.58364 | 0.05263 | 6.637 | 0/7,200 | 0.26605 |
| Rank-4 cold | 3,500/7,200 (48.61%) | 97.75% | 1,570/1,800 (87.22%) | 0.53525 | 0.03823 | 6.818 | 2/7,200 | 0.25680 |

TRL logs a mean of the per-group sample SDs as `reward_std`, not the dispersion over all 7,200 rewards. The mean within-rollout sample SD logged as `rewards/baseline_reward/std` was 0.39056, 0.39142, and 0.39083 respectively. Variation **between questions** is not a within-question learning signal. Equal-reward groups have exactly zero relative advantage, though KL can still contribute if enabled. The warm start raised sampled correctness by 5.26 pp and reduced invalid outputs from 159 to 35; it added just 17 groups with unequal rewards (+0.94 pp). `completions/clipped_ratio` counts sequences with no EOS in this TRL version; the cap had little opportunity to bind. Both policy-ratio clip rates were zero in every logged window for all three runs.

### What can be bounded, not reconstructed

`log_completions` was off; only windowed aggregate reward statistics remain. Equal-reward groups can be all correct (reward 1), all valid-wrong (0.1), or all invalid (0), and incorrect formats can produce reward variance even when nobody is correct. Aggregate sample and group counts give the following necessary bounds. The range endpoints for different columns need not occur together.

| Historical GRPO run | All four correct | All four valid-wrong | All four invalid | No correct sample (any format) | Both right and wrong |
|---|---:|---:|---:|---:|---:|
| Rank-8 cold | 735–841 | 750–855 | 0–22 | 788–895 | 75–208 |
| Rank-8 after SFT | 814–908 | 667–761 | 0–1 | 676–769 | 190–225 |
| Rank-4 cold | 720–842 | 727–847 | 0–24 | 770–891 | 84–228 |

The particularly high zero-advantage rate is consistent with concentrated, prompt-dependent outcome distributions. `1 - p^4 - (1-p)^4` is about 87% if one substitutes the global sampled correctness into the independent common-`p` binary model. That is not a prediction for these heterogeneous questions, shared prompt policies, or three-level rewards. The historical logs cannot recover exact group composition, per-difficulty sample success or variance, within-group answer diversity, or sampled-answer failure traces. A small fixed training-only probe with complete group membership would distinguish these cases without training on or selecting by test answers.

## Gradients, adapter motion, and the KL reference

All three histories record nonzero gradient norms and metadata confirms gradients only on LoRA. The sampled `grad_norm` is the preclip norm logged at the step ending each window; the median/range below summarizes those logged endpoints, not every optimizer step. Distinguish that optimizer gradient clipping from the zero *policy-ratio* clip rate above.

| Run | Logged grad norm: median [min, max] | Effective LoRA delta ‖ΔW‖F | Logged KL: first / median window / last | Whole-run mean KL |
|---|---|---:|---|---:|
| Rank-8 cold | 0.02767 [0.000567, 3.847] | 0.06517 from zero | 0.000769 / 0.002096 / 0.004711 | 0.002305 |
| Rank-8 after SFT | 0.45693 [0.00000364, 16.138] | 0.04462 from SFT (5.88% of its norm) | 0.119628 / 0.185879 / 0.134433 | 0.808129 |
| Rank-4 cold | 0.04009 [0.0000125, 3.606] | 0.06636 from zero | 0.000769 / 0.001837 / 0.002437 | 0.001989 |

Effective LoRA weights are `W = (alpha/r) * B @ A` per targeted linear layer, with the Frobenius norms combined across layers. Warm GRPO changed 540,670 of 540,672 stored entries; the RMS changes were `9.23e-5` for `A` and `8.44e-5` for `B`. The effective starting and ending norms were 0.75835 and 0.75422. Cold LoRA starts with effective `W=0` (PEFT initializes `B=0`); final cold `B` entry RMS was `1.27e-4` for rank 8 and `1.29e-4` for rank 4. Untrained random cold `A` tensors were not archived, so cold `A` changes are not measured here.

Both original rank-8 runs used the frozen base with LoRA disabled as their KL reference. Warm-start KL was already higher at the first log. A large outlier at step 390 (27.817 KL, 1.0341 logged loss) makes its mean unrepresentative; omitting that ten-step window gives mean KL about 0.194. At `beta=0.04`, the warm median window corresponds to a mean KL penalty around 0.00744 per logged token, versus about 0.000084 for cold. Those values describe the logged loss terms, not their gradient magnitudes. The evidence warrants testing the reference or KL strength independently; it does not show that KL alone caused the zero greedy deltas. No per-step optimizer state, held-out logit margins, or dense learning trajectory was archived. Near-zero reported cold loss is not by itself evidence of zero gradient for a centered advantage objective.

## What the arithmetic misses look like

| Expression form (50 validation examples each) | Frozen base | Rank-8 cold GRPO | Intermediate SFT | SFT → GRPO |
|---|---:|---:|---:|---:|
| `a + b` | 50 | 50 | 50 | 50 |
| `a - b` | 48 | 48 | 49 | 49 |
| `a * b` | 41 | 41 | 47 | 48 |
| `a + b * c` | 1 | 1 | 10 | 9 |
| `a * b - c` | 1 | 1 | 0 | 0 |
| `(a - b) * c` | 2 | 2 | 3 | 3 |

Representative saved predictions (the number shown is what followed `FINAL:`):

| ID | Expression | Answer | Base | Cold GRPO | Intermediate SFT | SFT → GRPO | Observation |
|---|---|---:|---:|---:|---:|---:|---|
| `validation_0077` | `62 - 50` | 12 | 22 | 22 | 12 | 12 | Easy subtraction slip fixed by SFT. |
| `validation_0072` | `31 * 9` | 279 | 281 | 281 | 287 | 279 | Warm GRPO's one gain. |
| `validation_0197` | `31 + 6 * 9` | 85 | 54 | 54 | 85 | 75 | Warm GRPO's one loss; base output matches just the product. |
| `validation_0020` | `72 * 85 - 44` | 6076 | 6120 | 6120 | 6104 | 6104 | Base and cold outputs match the product without subtraction. |
| `validation_0014` | `(99 - 42) * 8` | 456 | 300 | 300 | 304 | 216 | Hard composition remains wrong; GRPO changes the number, not correctness. |

Among the 49 frozen-base errors on `a + b*c`, nine match the partial sum `a+b`, and one matches the partial product `b*c`. None match the simple left-to-right `(a+b)*c` alternative. On hard failures, median absolute error fell from 80 (base) to 49 (SFT) and 50 (SFT → GRPO), without an exact-match gain. These patterns are compatible with partial-operation answers and numerical slips, but the completions show no intermediate calculations; they cannot identify the model's reasoning or distinguish all arithmetic and precedence mistakes. The fact that validation answers were already well formatted makes another format-only reward unlikely to address the observed bottleneck.

## Reproducing the retrospective

- The inputs are the saved [base validation CSV](outputs/base/validation/predictions.csv), [cold GRPO validation CSV](outputs/baseline/validation/predictions.csv), [SFT validation CSV](outputs/sft/validation/predictions.csv), [paired SFT CSV](outputs/sft_grpo/validation_sft/predictions.csv), [warm GRPO validation CSV](outputs/sft_grpo/validation/predictions.csv), and [rank-4 validation CSV](outputs/grpo_rank4_attention/validation/predictions.csv). Join one-to-one on `id` and assert the expressions, answers, and strata match, then count `correct` transitions and raw `completion` changes. The two-sided paired p-value is `min(1, 2 * sum(comb(n, j) for j in range(min(gains, losses) + 1)) / 2**n)` when `n = gains + losses > 0`. Classify the expression shapes from their operator kinds and whether they contain parentheses. Calculate absolute errors and partial-operation matches only on these already scored validation predictions, never in inference.
- Load the [cold rank-8 history](outputs/baseline/grpo/history.json), [warm history](outputs/sft_grpo/grpo/history.json), and [cold rank-4 history](outputs/grpo_rank4_attention/grpo/history.json) with `json`, keep rows containing `reward`, and weight the value in a row by `step - previous_step` (initial previous step 0). Accumulate group counts as `round(4 * steps * frac_reward_zero_std)` and sample counts as `round(16 * steps * rate)` before summing; logged rates agreed with the implied integer counts. `max(clip_ratio/low_mean)` and `max(clip_ratio/high_mean)` were both zero. See the [archived native config](outputs/sft_grpo/grpo/trainer_config.json) for generation batch, loss, and reference settings.
- For a group's target category, let `T` be the number of target completions in a window, `M` the number of mixed-reward groups, `Z` the number of equal-reward groups, and `U,V` the sample counts of the other two categories. For each possible pure-target group count `a` from 0 to `Z`, there are `L = T - 4*a` target completions left in mixed groups. The number `q` of such groups containing the target must satisfy `max(0, ceil(L/3), M - min(U,V)) <= q <= min(M, L)`. Each target-containing mixed group has one to three targets; each mixed group without the target uses both other categories. Take the minima/maxima of feasible `a`, `q`, or `a+q`, and sum per-window bounds. Subtract any-correct bounds from the total to obtain no-correct bounds.
- Load adapter tensors on CPU with `safetensors.numpy.load_file` from the historical [cold adapter](outputs/baseline/final_adapter/adapter_model.safetensors), [SFT intermediate adapter](outputs/sft_grpo/sft_adapter/adapter_model.safetensors), [warm adapter](outputs/sft_grpo/final_adapter/adapter_model.safetensors), and [rank-4 adapter](outputs/grpo_rank4_attention/final_adapter/adapter_model.safetensors). To replicate the effective norm, pair `lora_A`/`lora_B` keys in each layer, compute each matrix in float64 with the saved `lora_alpha/r` (2 for these runs), subtract on matched layers, sum squared entries across layers, and take the square root.
