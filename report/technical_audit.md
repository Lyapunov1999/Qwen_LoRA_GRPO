# Technical audit

## Scope and Git reconstruction

The audit examined all locally reachable commits and refs, reflogs, snapshot diffs, current source and tests, the four supplied CSVs, and the ignored experiment tree. It used `git show` and `git diff` without checking out old snapshots or editing historical artifacts. The experiment-to-commit map describes the closest implementation snapshot, not a cryptographic assertion that each training process ran a clean tree at that exact SHA: most archived run metadata does not embed a Git SHA. The local `origin/main` ref was not refreshed from the network.

| Snapshot | Role and most useful evidence |
| --- | --- |
| `c3815a3deceebf18ca8c643b45b5e1b0e58d16ae` | Initial data and sample submission. Split files remain unchanged through the four rounds. |
| `6456e15575f2c74e74e8c206a802d97d3bea3687` | Run 1: first SFT, native GRPO, LoRA budget and greedy evaluator. Historical `train.py`, `rewards.py`, `configs/baseline.yaml`, and `outputs/{base,baseline,sft,sft_grpo,grpo_rank4_attention}/`. |
| `d19a88061538b8ff25073e9fbeaba97d1c16689d` | Run 2: fixed development split, adapter/schedule screens and rollout telemetry. `configs/improve/`, `DIAGNOSIS.md`, and `outputs/improve/`. |
| `fc330b5d434a61407df5af415e5a46180b38e1d5` | Run 3: stronger diagnostics, checkpoint evaluation/resume and seed-paired confirmation. `run_round3.py`, the two `reports/ROUND3_*.md` notes, and `outputs/round3/`. Local `origin/main` and `origin/HEAD` point here. |
| `f687ed885bcf392c071f94403265ee125dcac0c0` | Run 4: trace generation, research-only training and process-reward arms. Local `main`. `arithmetic_traces.py`, `research_data.py`, `process_reward.py`, `run_round4.py`, `audit_supervision.py`, the Round 4 notes, and `outputs/round4/`. |

No other local branch, stash, tag or unreachable commit was observed. The ignored tree includes full optimizer/RNG checkpoints, LoRA tensors, seed metadata, per-question and per-rollout outputs, sampled diagnostics, local CSV exports, smoke runs and plotting products. `.hf-cache` provided the base architecture and generation configuration; the installed TRL 0.22.2 implementation was inspected for masks, reference logits, ratio and loss normalization. Native and resolved run configs take precedence over templates, e.g. the Run 3 template's rank 14 and 320 steps are not the promoted rank 8 and 240-step schedule.

The pinned model and tokenizer revision is `7ae557604adf67be50417f59c2c2f167def9a775`. The project specifies Python 3.12, PyTorch 2.11.0 (CUDA 12.8 wheel in the archive), Transformers 4.56.2, PEFT 0.17.1 and TRL 0.22.2. See the [installation and replay notes](../README.md), [dependency pins](../requirements.txt), [Run 3 reconstruction](../reports/ROUND3_RESULTS.md) and [Run 4 reconstruction](../reports/ROUND4_RESULTS.md). Run 2's second GRPO seed reuses the same E5 adapter rather than replicating SFT; Runs 3 and 4 train a fresh SFT adapter for each listed seed.

| Allocation variant | Rank / alpha | Trainable parameters |
| --- | --- | ---: |
| Q/V, main route in every round | 8 / 16 | 540,672 |
| All attention, Run 1 | 4 / 8 | 540,672 |
| Gate-only, Run 2 | 4 / 8 | 552,960 |
| Q/V + gate/up, Run 2 | Q/V 4 / 8; gate/up 1 / 2 | 546,816 |
| Q/V + down, Run 2 | Q/V 8 / 16; down 3 / 6 | 955,392 |
| Q/V capacity variants, Run 3 | 12 / 24; 14 / 28 | 811,008; 946,176 |
| All attention, Run 3 | 7 / 14 | 946,176 |

Run 3 also verified Q/V ranks 10 and 13 at 675,840 and 878,592 parameters, without measuring accuracy. The held-out Run 3 sampling diagnostic gave 17/24 Hard pass@32 with sampled accuracy 135/768 at temperature 1 and top-p .95; seven questions never yielded a correct sample. Sampling accuracy, greedy accuracy and mixed-group yield are distinct metrics.

## Independently checked evidence

| Claim | Cross-check and source |
| --- | --- |
| Dataset and split | Recomputed all 2,100 supplied train/validation labels with explicit integer operations for the six source forms. Verified balanced shapes in the supplied splits (300/50/100 per form) and no exact expression overlap after whitespace normalization. Development is balanced by difficulty, not form. |
| Formal accuracy and seed deltas | Reparsed archived terminal lines and joined to source validation IDs, checking uniqueness, expression, label, difficulty and stored correctness. This reproduces the selected Run 1–4 scores, formal per-seed pairs and Run 3 step-120 comparison. The report script verifies 26 formal files and emits `figures/formal-counts.csv` with a path for each row. A wider consistency check on 229 historical metrics/prediction pairs used stored correctness flags, not independent raw parsing at every checkpoint. |
| Run 4 development and traces | Reparsed B–I at step 315 (and checked the earlier checkpoints where present), the fixed reward arms and seed-42 full-train predictions. B→G yielded 42 gains, no losses; C at step 105 was already 112/120. Cross-checked all 1,800 full Mixed targets (3,058 printed equations) and counted 479 genuinely expanded Hard targets in the saved `training_traces.json`. Read raw strings and per-component data under `outputs/round4/diagnostics/results/`; reports' trace attributions are about visible equations, not model internals. |
| Parameters and cost | Computed counts from the pinned architecture and read adapter headers, archived PEFT configurations and training metadata. Checked stored LoRA A/B tensors for 14 historical adapters and selected Run 4 manifest/config. Use `metadata.json` for stage times, peak CUDA allocation in bytes and training/token counters; these are not end-to-end throughput. Run 1 standalone and sequential SFT adapters are byte-identical; Run 3 selected `best_adapter` matches step 120, not the final step 240. |
| Rollout signal | Reconstructed Run 1 counts from windowed `grpo/history.json` and validated group/completion budgets from native `trainer_config.json`; rejoined Run 4 `grpo/rollouts.jsonl` to training gold and regrouped by native rollout identities. Verified 36/960 informative groups for the three formal Outcome runs and no additional informative groups from the process/combined alternatives. |
| Generalization diagnostics | Reparsed saved OOD completions and checked matched source IDs, altered expressions and comparison subsets in `outputs/round4/diagnostics/{altered_number_battery,operator_shift_battery}/`. Excluding the exact derived collision gives Mixed 46/47; excluding two additional commutative training equivalents gives 44/45. Verified Mixed 23→17/24 on operator shifts and equal 20/24 for C and H at 210 steps. |
| Protocol and exports | Read `outputs/round3/_early_stop.py` and verified the secondary analysis record, and `outputs/round4/_stage_e.py` plus `confirmation_plan.json` for the locked development-selected schedule. Joined saved files to the 600-ID template in order. The selected R3 and research R4 CSVs match their companion parsed completions and recorded hashes; this verifies data lineage, not test correctness or upload. |

### Remaining gaps and cautions

- Run 1 archived aggregate windows do not retain individual rollout completions or group membership. Exact per-difficulty or within-question rollout composition cannot be recovered. A three-epoch warm-start config exists, but no corresponding completed Run 1 result was found.
- The Run 2 E3 warm-start result is a separate exploratory, validation-selected headline, not a third E5 replication; the archive does not establish preregistration for it. Run 3 step 120 is explicitly secondary, chosen after reviewing fixed endpoints, despite borrowing an earlier step visible on development. Run 4 locked the training schedule before formal runs, but choosing its highest seed remains a descriptive maximum on the same validation set.
- Run 4 Mixed SFT vs. final-only is matched for prompt, model, examples and steps, not token budget, inference length or wall time. No formal token-matched answer-only control or multi-seed process-reward arm was found. No full GPU retraining was performed for this audit. The saved Run 3 CPU continuation experiment tests engineering resumability, not exact full-scale GPU reproducibility.
- The repository reports that no matching official competition rules were found. This audit did not establish external permission or prohibition. `submit.py` rejects research-only metadata/configuration, and `train.py` bars research warm starts into non-research runs. Run 4's blanket research designation includes its prompt-matched answer-only control.
- The tracked Round 4 summary says no new submission CSV was generated. The ignored `outputs/round4/submission_run4.csv`, companion predictions and `submission_run4_inference.json` show that a **local** export was produced later from `formal_grpo_binary_s42/grpo/checkpoint-80`, using direct evaluation helpers, not the eligibility-guarded `submit.py` CLI. The manifest records research-only status and consistent source/adapter/output hashes. There is no evidence of upload, official test labels or a leaderboard score. The best locally eligible validation result remains the Run 3 selected 182/300; even that is not independent test accuracy.

## Rebuild the report

From the repository root, run `powershell -NoProfile -ExecutionPolicy RemoteSigned -File report/generate_figures.ps1` (or `pwsh -NoProfile -File report/generate_figures.ps1` where local scripts already run) to validate the archived counts and rebuild the plot data. From inside `report/`, run `latexmk -pdf main.tex` or `tectonic main.tex`. The packaged figure data also allow a LaTeX build without the ignored experiment archives. The figures are vector plots drawn by PGFPlots from the packaged data; the script reads prediction and diagnostic artifacts and writes only beneath `report/figures/`.

