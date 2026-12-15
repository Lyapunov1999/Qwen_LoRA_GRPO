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

### Rules evidence

The supplied CSVs contain 1,800 training, 300 validation, and 600 test examples, balanced by difficulty. The official competition rules, handout, and starter notebook for these CSVs were not supplied in this checkout. The baseline implements the settings given in the brief; other training defaults are explicit project choices. Until those official sources are available, the parser requires one terminal, standalone `FINAL: <signed integer>` line, and invalid outputs retain the `-999999` placeholder from the supplied template. Verify those two behaviors against the official instructions before uploading the CSV.
