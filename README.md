# Arithmetic reasoning with LoRA, SFT, and GRPO

Train adapters for **Qwen/Qwen2.5-0.5B-Instruct** on the supplied arithmetic questions. The base weights stay frozen, and training fails if more than 1,000,000 parameters or anything other than LoRA's A/B weights is trainable. The default rank-8 q/v adapter trains **540,672 parameters**.

## Setup

Use Python 3.12. For an NVIDIA GPU, install the CUDA 12.8 build of PyTorch before the remaining package pins:

```sh
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   Linux: source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

The frozen weights and tokenizer use revision `7ae557604adf67be50417f59c2c2f167def9a775` by default. They download from Hugging Face on first use. Once cached, set `HF_HUB_OFFLINE=1` to run offline; set `HF_HUB_CACHE` if the snapshot is outside the default cache. `precision: auto` uses BF16 on supported CUDA GPUs and FP32 otherwise. FP32 is suitable for CPU checks but full training is intended for one CUDA GPU. To reduce VRAM use, lower `per_device_train_batch_size` and increase `gradient_accumulation_steps` proportionally; the GRPO generation batch must be divisible by `num_generations`.

## Verify and run the controlled comparisons

```sh
python train.py --config configs/sft_grpo.yaml --smoke --output-dir outputs/smoke
```

The smoke run exercises both native trainers on a small subset of the training CSV, verifies that gradients land only on LoRA weights, saves both checkpoints, and greedily evaluates six validation rows. It is not eligible for submission. For reruns, choose a new output directory or omit `--output-dir` to get a timestamped one. After the smoke run passes:

| Question | Configs to compare | What is held fixed |
| --- | --- | --- |
| A. Training objective | `base`, `baseline`, `sft`, `sft_grpo` | Prompt, evaluation protocol, and LoRA settings wherever applicable |
| B. SFT warm-start strength | `baseline`, `sft_grpo`, `sft3_grpo` | The same GRPO settings after 0, 1, or 3 SFT epochs |
| C. LoRA allocation | `baseline`, `grpo_rank4_attention` | The same 540,672 trainable parameters and GRPO settings; `alpha/r` stays at 2 |
| D. GRPO settings | Copy `baseline` and change one factor | Start with one change: temperature, group size, a binary reward, KL coefficient, or curriculum |

```sh
python train.py --config configs/base.yaml --output-dir outputs/base
python train.py --config configs/baseline.yaml --output-dir outputs/baseline
python train.py --config configs/sft.yaml --output-dir outputs/sft
python train.py --config configs/sft_grpo.yaml --output-dir outputs/sft_grpo
python train.py --config configs/grpo_rank4_attention.yaml --output-dir outputs/grpo_rank4_attention
python plot.py --experiment outputs/base outputs/baseline outputs/sft outputs/sft_grpo outputs/grpo_rank4_attention --output outputs/comparison.png
```

Compare GRPO-only vs. frozen base, and SFT+GRPO vs. the **same run's intermediate SFT checkpoint**, to isolate each GRPO contribution. Select the submission checkpoint by validation accuracy among the eligible GRPO runs only. Do not choose hyperparameters from test predictions. No search runs automatically.

SFT uses a native conversational prompt/completion dataset with loss only on completion tokens. GRPO uses four samples per question with up to 64 new tokens by default. The baseline rewards a valid correct answer with 1.0, a valid wrong answer with 0.1, and invalid output with 0.0. Set `grpo.reward: binary` for 1/0 correctness. Set `grpo.curriculum: easy_to_hard` (or `hard_to_easy`) to order training examples and disable native shuffling; difficulty is never given to the model. The group size, generation temperature, top-p, clipping epsilon, rollout iteration count, reward scaling, loss normalization, training schedule and seeds are configurable. With nonzero KL coefficient `beta`, TRL computes the reference logits with LoRA disabled, so the reference is **the frozen pretrained base**, not the SFT adapter. With `beta: 0` there is no KL reference pass. SFT+GRPO keeps the same live adapter and releases the SFT trainer and optimizer before GRPO.

Compare the validation and GRPO diagnostics together. For independent binary correctness with single-sample accuracy `p` and group size `G`, an informative group has probability `1 - p**G - (1-p)**G`. This is a motivation, not a prediction for the three-level reward or dependent samples. With group reward scaling, `frac_reward_zero_std` measures equal-reward groups (independent of which reward value was shared); with batch reward scaling, TRL 0.22.2 reports zero batch standard deviation instead.

## Evaluation and submission

```sh
python evaluate.py --base-model
python evaluate.py --adapter outputs/sft_grpo/sft_adapter
python evaluate.py --adapter outputs/sft_grpo/final_adapter
# Replace the path if a different completed GRPO run wins on validation.
python submit.py --adapter outputs/sft_grpo/final_adapter
```

Validation and test both use the saved chat prompt, a fixed parser, and one greedy sequence per question (one beam, no sampling, max 128 new tokens). Only the CSV's `expression` field is included in the prompt. To compare a custom prompt against frozen base, put that same prompt in a `mode: base` config and run the base experiment with it.

Outputs include the resolved config, trainer args, training histories, device/time/peak CUDA allocation, package versions, and validation metrics and predictions, including representative successes and failures. `validation_sft/` and `sft_adapter/` record the SFT stage of a sequential experiment. The final adapter is written to `final_adapter/`; `submit.py` requires completed non-smoke GRPO metadata. The resulting `submission.csv` has exactly 600 rows in the supplied template's ID order and only `id,answer`. A test prediction audit is saved beside it.

## Measured validation results

These are single-seed (42), BF16 runs on the RTX 5080 Laptop GPU. Each row uses all 300 validation questions, 100 per difficulty.

| Run | Overall | Easy | Medium | Hard |
| --- | ---: | ---: | ---: | ---: |
| Frozen base | 47.7% | 98% | 42% | 3% |
| GRPO only (q/v, rank 8) | 47.7% | 98% | 42% | 3% |
| SFT only | 53.0% | 99% | 57% | 3% |
| SFT → GRPO (q/v, rank 8) | 53.0% | 99% | 57% | 3% |
| GRPO only (q/k/v/o, rank 4) | 47.7% | 98% | 42% | 3% |

The intermediate SFT checkpoint also scored 53.0%. Rank-8 GRPO alone did not change which validation questions the frozen base got right. After SFT, GRPO changed two correctness outcomes: one gain and one loss. Neither baseline comparison showed a net greedy accuracy gain from GRPO under these settings. Spreading the same parameter budget across all four attention projections did not change the aggregate or per-difficulty accuracy.

The warm start raised sampled correctness during GRPO from 48.5% to 53.8%. The share of groups whose rewards differed rose from 11.6% to 12.5% over training (11.5% to 12.0% in the first 50 steps). Those are observed three-level reward statistics from one run per setting, not evidence that the warm start consistently improves the informativeness of GRPO groups.

The SFT → GRPO checkpoint was selected for submission because it had the highest validation accuracy among completed GRPO runs. Reloading it reproduced all 300 validation completions. The [submission CSV](outputs/sft_grpo/submission.csv) has the 600 IDs in template order, with no invalid predictions and no fallback answers. See the [comparison plot](outputs/comparison.png), [selected checkpoint's validation metrics](outputs/sft_grpo/validation/metrics.json), and [representative predictions](outputs/sft_grpo/validation/representative_predictions.csv).

## Follow-up: stronger SFT and more informative GRPO

The [historical diagnosis](DIAGNOSIS.md) compares saved predictions, gradients, effective LoRA updates, and rollout distributions. Most original GRPO groups had equal rewards rather than a formatting or truncation problem. Native TRL 0.22.2 uses the frozen base as the KL reference for a PEFT warm start when `beta > 0`. With one policy iteration and rollout refresh aligned to every optimizer step, the old log probabilities are the detached current log probabilities, so the absence of policy-ratio clipping in the historical runs is expected.

Development runs hold out 40 questions per difficulty from the supplied training CSV using fixed split seed 103, train only on the remaining 1,680 rows, and cannot produce a submission. On this 120-question split, the frozen default prompt scored 53.3%; explicitly requesting operation-by-operation reasoning scored 51.7%, with eight invalid outputs rather than zero. The follow-up kept the default prompt, answer-only targets, and the same completion-only objective.

| SFT screen (development only) | Trainable | Epoch 1 | Epoch 3 | Epoch 5 | Epoch 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| q/v rank 8, LR 1e-4 | 540,672 | 60.8% | 61.7% | **66.7%** | — |
| q/v rank 8, LR 2e-4 | 540,672 | 60.8% | 63.3% | — | — |
| gate rank 4, LR 2e-4 | 552,960 | 61.7% | 60.8% | — | — |
| q/v rank 4 + gate/up rank 1, LR 2e-4 | 546,816 | 63.3% | 65.0% | — | — |
| q/v rank 8, LR 1e-4, longer horizon | 540,672 | — | — | 66.7% | 65.8% |
| q/v rank 8 + down rank 3, LR 1e-4 | 955,392 | — | 60.8% | 62.5% | — |

```sh
python train.py --config configs/improve/sft_attention.yaml --dev --output-dir outputs/improve/dev_sft_attention
python train.py --config configs/improve/sft_attention.yaml --output-dir outputs/improve/full_sft_attention
python explore.py --base-model --exclude-dev --out-dir outputs/improve/explore_base
python explore.py --adapter outputs/improve/dev_sft_attention/final_adapter --exclude-dev --out-dir outputs/improve/explore_sft
python explore.py --adapter outputs/improve/dev_sft_attention/final_adapter --exclude-dev --group-sizes 4 8 --temperatures 1.0 1.2 --top-p 0.95 --out-dir outputs/improve/explore_sft_top_p95
python plot_explore.py --experiment outputs/improve/explore_base outputs/improve/explore_sft outputs/improve/explore_sft_top_p95
```

The rollout probes sample only training questions. They use the same ordered sample prefixes for group sizes 4, 8, and 16 for paired comparisons; the timing and memory reported in this mode apply to the largest actually generated group. `--independent-groups` profiles each group size directly. No sampled test completions are used for selection.

The promoted SFT run trained on all 1,800 supplied examples. On official validation its epoch 1, 3, and 5 checkpoints scored 54.7%, 58.0%, and 57.3%, respectively. The five-epoch checkpoint fixed 16 previously wrong predictions and lost three relative to the original 53.0% SFT checkpoint (exact paired `p=0.0044`). The epoch-5 warm start was chosen by the development split, not by those validation snapshots.

The selected probe setting was `G=8, T=1.0, top_p=0.95`. On the same 36 training prompts, pass@1 was 66.7%, pass@8 was 83.3%, and format compliance was 100%. Of the groups, 61.1% were all correct, 16.7% all incorrect, and 22.2% mixed. The mixed rates were 0% easy, 16.7% medium, and 50.0% hard; this motivated testing a hard-focused curriculum that retains every training example. The corresponding 16-sample top-p 1.0 trial reached 25.0% mixed groups but used twice the samples per group. Neither raising the temperature to 1.2 at top-p 0.95 nor assuming that 16 samples were cheaper per informative group was justified by this probe.

### GRPO screening and promotion

All short GRPO runs start at the same development SFT checkpoint (66.7% overall, 27.5% hard) and run 96 optimizer steps with native DAPO loss. Each variant in the first block differs from the uniform control by one factor. The last two variants differ from the lower-LR control by one factor. The final column counts groups with different optimization rewards, not simply different text.

| Development GRPO setting | Overall | Hard | Informative groups |
| --- | ---: | ---: | ---: |
| LR 5e-5, uniform, binary, no KL | 63.3% | 20.0% | 19.5% |
| LR 5e-5, hard-focused | 62.5% | 22.5% | 25.0% |
| LR 5e-5, KL beta 0.005 to frozen base | 63.3% | 22.5% | 20.6% |
| LR 5e-5, 0.02 for valid-wrong outputs | 64.2% | 20.0% | 21.4% |
| LR 1e-5, uniform, unscaled binary | 66.7% | 27.5% | 23.7% |
| LR 1e-5, two updates per rollout | 65.0% | 20.0% | 26.0% |
| LR 1e-5, group-scaled binary | 66.7% | 30.0% | 24.2% |

More informative groups did not guarantee better greedy accuracy. The hard-focused trial produced the biggest share of informative groups among the high-LR settings, but lost five greedy answers and gained none. Reducing the LR from 5e-5 to 1e-5 shrank the uniform run's LoRA parameter L2 update from 0.280 to 0.069 and preserved all greedy correctness flags. Two updates per rollout exercised native policy clipping (about 0.17% of tokens), but provided only 192 fresh prompt groups under the same optimizer-step budget, versus 384 without reuse. Group scaling tied the unscaled lower-LR run overall and shifted one correct answer from medium to hard, the stated tie-breaker for promotion.

```sh
python train.py --config configs/improve/grpo_dev_scaled.yaml --dev --warm-start-adapter outputs/improve/dev_sft_attention/final_adapter --output-dir outputs/improve/grpo_dev_scaled
python train.py --config configs/improve/grpo_full.yaml --warm-start-adapter outputs/improve/full_sft_attention/final_adapter --output-dir outputs/improve/grpo_full
python train.py --config configs/improve/grpo_full_repeat.yaml --warm-start-adapter outputs/improve/full_sft_attention/final_adapter --output-dir outputs/improve/grpo_full_repeat
python train.py --config configs/improve/grpo_full.yaml --warm-start-adapter outputs/improve/full_sft_attention/sft/epoch_3 --output-dir outputs/improve/grpo_full_epoch3
```

The promoted setting runs 160 optimizer steps. Seeds 42 and 123 vary the GRPO seed from the same SFT checkpoint; the epoch-3 run separately checks sensitivity to the SFT starting point. The comparison script aggregates reward statistics by fresh rollouts and optimization statistics by steps, so the reused-rollout run does not count the same prompts twice.

### Follow-up validation results and selected checkpoint

| SFT warm start | GRPO seed | Before | After | Easy / medium / hard after | Wrong → right / right → wrong | Exact paired p |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 5 epochs | 42 | 57.3% | 58.7% | 99% / 70% / 7% | 7 / 3 | 0.344 |
| 5 epochs | 123 | 57.3% | 57.3% | 100% / 66% / 6% | 6 / 6 | 1.000 |
| **3 epochs** | **42** | **58.0%** | **59.3%** | **100% / 70% / 8%** | **5 / 1** | **0.219** |

The eligible winner is the three-epoch warm start followed by GRPO. It improved on the original 53.0% submission checkpoint by **6.3 percentage points** (21 fixes and two regressions on the same 300 questions). Most of the improvement came from SFT: GRPO added 1.3 points on each seed-42 run and no net improvement on seed 123. The paired tests give no clear evidence for a reproducible incremental GRPO benefit. Hard arithmetic remains the largest gap. The final GRPO stage used 540,672 trainable parameters, took 84 seconds, peaked at 4.75 GiB of CUDA allocation, and logged informative rewards for 27.0% of its 640 prompt groups.

- [Consolidated comparison CSV](outputs/improve/comparison.csv), [validation plot](outputs/improve/validation_comparison.png), [SFT development plot](outputs/improve/sft_development.png), [GRPO development plot](outputs/improve/grpo_development.png), and [exploration plot](outputs/improve/explore_sft_top_p95/exploration.png).
- [Selected adapter](outputs/improve/grpo_full_epoch3/final_adapter), [resolved configuration](outputs/improve/grpo_full_epoch3/resolved_config.yaml), and [representative validation predictions](outputs/improve/grpo_full_epoch3/validation/representative_predictions.csv). Reloading the adapter reproduced all 300 validation completions. The [new submission CSV](outputs/improve/grpo_full_epoch3/submission.csv) has exactly 600 unique IDs in template order, all with valid parsed integer answers; no fallback was used.

```sh
python submit.py --adapter outputs/improve/grpo_full_epoch3/final_adapter
python plot.py --experiment outputs/sft_grpo outputs/improve/full_sft_attention outputs/improve/grpo_full outputs/improve/grpo_full_repeat outputs/improve/grpo_full_epoch3 --output outputs/improve/validation_comparison.png
```

### Rules evidence

The supplied CSVs contain 1,800 training, 300 validation, and 600 test examples, balanced by difficulty. The pipeline enforces the brief's pinned base and 1,000,000-trainable-parameter cap, restricts training to the supplied training CSV, uses one greedy completion of at most 128 new tokens per test ID, follows the supplied two-column template, and rejects submission checkpoints without completed GRPO or from development runs. The official competition rules, handout, and starter notebook for these CSVs were not supplied in this checkout, so the parser's strict single terminal `FINAL: <signed integer>` convention is interpreted from the brief, and the invalid fallback `-999999` comes from the sample template rather than an independently verified handout.

## Round 3: checkpoints, fit diagnostics, and controlled sweeps

See the [round-three report](reports/ROUND3_RESULTS.md) for the controlled development results and formal validation, and the [historical fit and error audit](reports/ROUND3_DIAGNOSTICS.md) for all 1,800 training predictions per historical checkpoint, arithmetic-shape breakdowns, the native SFT mask audit, and effective LoRA updates.

```sh
python evaluate.py --adapter outputs/improve/full_sft_attention/sft/epoch_3 --split train --out-dir outputs/round3/diagnostics/train_round2_sft_e3
python run_round3.py sft_r14_dev --stage sft --rank 14
python explore.py --adapter outputs/round3/sft_r14_dev/best_adapter --split development --group-sizes 4 8 16 32 --sampling 1.0:0.95 0.7:0.9 --batch-size 4 --out-dir outputs/round3/sampling/r14
python run_round3.py grpo_r14_dev --stage grpo --warm-start-adapter outputs/round3/sft_r14_dev/best_adapter
python plot_round3.py --root outputs/round3
```

The launcher makes a uniquely named YAML for each run. Use `--set learning_rate=0.0002` for a stage-level override, `--set lora.r=7` for a LoRA setting, or `--set run.train_eval_per_difficulty=-1` to evaluate the entire optimization set. `--formal` trains on all supplied training data without checkpoint-by-checkpoint selection on official validation; set epochs or GRPO steps from the development results first. Training accuracy in checkpoint history is a fixed stratified sample by default in the round-three configs, not whole-set accuracy.

Every SFT epoch and each GRPO checkpoint interval writes native `checkpoint-N` directories with model adapter, optimizer, scheduler, Trainer, and RNG state. SFT can also set `checkpoint_steps: 50`; GRPO defaults to 40 steps. The per-stage `checkpoint_history.json` records checkpoint metrics and cumulative costs; `final_adapter` is always the last weights, and `best_adapter` is a copy of the highest-accuracy held-out checkpoint (earliest tie), or the final checkpoint if periodic scoring is disabled. GRPO warm starts and submissions use a fixed answer parser and never pass validation/test labels to training. To resume an interrupted run from its latest complete checkpoint, use the original arguments, including the same `--dev` and warm-start adapter if applicable:

```sh
python train.py --config outputs/round3/sft_r14_dev/original_config.yaml --dev --output-dir outputs/round3/sft_r14_dev --resume-from-checkpoint outputs/round3/sft_r14_dev/sft/checkpoint-105
```

This example assumes the run is incomplete and step 105 is the latest complete checkpoint. Resume preserves the original scheduler horizon and uses TRL's saved rollout state where applicable. Do not treat a longer run's intermediate checkpoint as equivalent to an independent short run with a different warmup or decay horizon. An eligible GRPO `best_adapter` can be submitted only when it matches the recorded GRPO checkpoint byte for byte; the `final_adapter` CLI continues to work as before.

Round three's selected eligible checkpoint reached **60.67%** on official validation (Easy / Medium / Hard: 100% / 72% / 10%). It was the seed-42 GRPO step-120 checkpoint from a secondary stopping-point comparison. The predeclared three-seed, 240-step comparison averaged **58.44% both before and after GRPO**. Rebuild the selected submission with:

```sh
python submit.py --adapter outputs/round3/formal_grpo_s42/best_adapter --output outputs/round3/submission.csv
```

## Round 4: arithmetic supervision (research only)

[Round-four report](reports/ROUND4_RESULTS.md) separates verified historical competition outputs from research experiments. No official rules covering generated calculation targets, derived questions, or process rewards were available. New paths require `research_only: true`, cannot initialize non-research training, and are rejected by the submission command. The existing round-three adapter and submission remain unchanged.

The research runner holds Q/V rank 8, α 16, the pinned and frozen base, the existing optimizer, and the terminal `FINAL: <integer>` parser fixed. Greedy evaluation keeps the existing 128-token cap; the matched GRPO arms use 64 rollout tokens. SFT verifies every fit-only target against the train CSV using exact arithmetic, records its trace, and fails closed on invalid or over-budget targets. Neither the answer evaluator nor submission inference uses those targets or a solver to generate predictions.

```sh
python -m unittest discover -s tests -v
python run_round4.py steps_replay --stage sft --supervision steps
python run_round4.py mixed_replay --stage sft --supervision mixed
python run_round4.py combined_replay --stage grpo --warm outputs/round4/mixed_replay/best_adapter --reward combined --max-steps 80
python summarize_round4_rollouts.py outputs/round4/combined_replay --out-dir outputs/round4/combined_replay_rollouts
```

Add `--full` only for research confirmation: it trains on all supplied training rows and evaluates formal validation at the fixed stopping point, without selecting on it. Development is the default. The auxiliary process scorer verifies a canonical connected prefix and is intentionally conservative about alternate derivations; see the [reward tests](reports/ROUND4_REWARD_TESTS.md) for actual scores on adversarial outputs.

Three fixed seeds averaged **96.89% after mixed SFT** and **98.00% after binary GRPO** on the formal validation split in research runs. The fixed development process/combined reward comparisons did not add informative groups or exceed the binary arm. The 98.33% research checkpoint is not submission-eligible; the separately verified 60.67% round-three submission remains the best under the known competition constraints.
