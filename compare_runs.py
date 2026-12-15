"""Consolidate saved validation/development checkpoints and paired deltas into CSV."""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import yaml

from data import DIFFICULTIES


GRPO_METRICS = {
    "reward": "reward",
    "within_group_reward_sd": "reward_std",
    "rollout_reward_sd": "rewards/baseline_reward/std",
    "rollout_correct_rate": "rewards/correct_answer_rate/mean",
    "rollout_format_rate": "rewards/format_compliance_rate/mean",
    "all_correct_group_rate": "rewards/all_correct_group_rate/mean",
    "all_incorrect_group_rate": "rewards/all_incorrect_group_rate/mean",
    "mixed_correctness_group_rate": "rewards/mixed_correctness_group_rate/mean",
    "informative_group_rate": "rewards/informative_group_rate/mean",
    "zero_advantage_group_rate": "rewards/zero_advantage_group_rate/mean",
    "kl": "kl",
    "entropy": "entropy",
    "rollout_mean_tokens": "completions/mean_length",
    "rollout_no_eos_rate": "completions/clipped_ratio",
    "policy_clip_rate": "clip_ratio/region_mean",
}
GRPO_FIELDS = (*GRPO_METRICS, "rollout_batches", "rollout_groups")
OPTIMIZATION_METRICS = {"kl", "entropy", "policy_clip_rate"}
PAIR_FIELDS = ("paired_reference", "paired_examples", "paired_wins", "paired_losses", "paired_delta", "paired_p_exact")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def weighted_grpo_metrics(path, config):
    values = dict.fromkeys(GRPO_FIELDS)
    if not path.is_file():
        return values
    totals, weights = {}, {}
    previous_step = 0
    settings = config.get("grpo", {})
    native = read_json(path.with_name("trainer_config.json"))
    accumulation = native["gradient_accumulation_steps"]
    generation_interval = native["steps_per_generation"] * native["num_iterations"]
    previous_rollouts = 0
    use_native_group_std = settings.get("scale_rewards", "group") in {"group", "none"}
    for row in read_json(path):
        if "reward" not in row:
            continue
        step_weight = row["step"] - previous_step
        previous_step = row["step"]
        if step_weight <= 0:
            raise ValueError(f"GRPO logging steps are not strictly increasing in {path}")
        # Native TRL generates on microstep 0, then once per generation interval.
        rollouts = (previous_step * accumulation + generation_interval - 1) // generation_interval
        rollout_weight = rollouts - previous_rollouts
        previous_rollouts = rollouts
        for output, source in GRPO_METRICS.items():
            if output == "rollout_reward_sd":
                source = {
                    "binary": "rewards/correct_answer_rate/std",
                    "low_format": "rewards/low_format_reward/std",
                    "process": "rewards/process_reward/std",
                    "combined": "rewards/combined_reward/std",
                }.get(settings.get("reward"), source)
            value = row.get(source)
            if value is None and use_native_group_std and "frac_reward_zero_std" in row:
                if output == "zero_advantage_group_rate":
                    value = row["frac_reward_zero_std"]
                elif output == "informative_group_rate":
                    value = 1 - row["frac_reward_zero_std"]
            weight = step_weight if output in OPTIMIZATION_METRICS else rollout_weight
            if value is not None and weight:
                totals[output] = totals.get(output, 0) + weight * value
                weights[output] = weights.get(output, 0) + weight
    for output in weights:
        values[output] = totals[output] / weights[output]
    values["rollout_batches"] = previous_rollouts
    values["rollout_groups"] = previous_rollouts * native["generation_batch_size"] // native["num_generations"]
    return values


def paired_result(before, after, difficulty=None):
    def load(path):
        with (path / "predictions.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if difficulty is not None:
            rows = [row for row in rows if row["difficulty"] == difficulty]
        indexed = {row["id"]: row for row in rows}
        if len(rows) != len(indexed):
            raise ValueError(f"Duplicate prediction IDs in {path}")
        return indexed

    previous, current = load(before), load(after)
    if not previous or previous.keys() != current.keys():
        raise ValueError(f"Cannot pair differing evaluation IDs: {before} and {after}")
    wins = losses = 0
    for question_id, first in previous.items():
        second = current[question_id]
        if any(first[field] != second[field] for field in ("expression", "difficulty", "answer")):
            raise ValueError(f"Mismatched evaluation row {question_id}: {before} and {after}")
        a, b = first["correct"], second["correct"]
        if a not in {"True", "False"} or b not in {"True", "False"}:
            raise ValueError(f"Cannot pair unscored predictions for {question_id}")
        wins += a == "False" and b == "True"
        losses += a == "True" and b == "False"
    discordant = wins + losses
    p_value = (
        min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(wins, losses) + 1)) / 2**discordant)
        if discordant else None
    )
    values = (str(before), len(previous), wins, losses, (wins - losses) / len(previous), p_value)
    return dict(zip(PAIR_FIELDS, values, strict=True))


def read_run(run):
    metadata = read_json(run / "metadata.json")
    config_path = run / "resolved_config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    split = metadata.get("evaluation_split", "development" if metadata.get("development") else "validation")
    metrics_pattern = re.compile(rf"{re.escape(split)}(?:_sft|_epoch_([0-9]+))?")
    checkpoints = []
    for metrics_path in run.glob("*/metrics.json"):
        folder = metrics_path.parent
        if not (match := metrics_pattern.fullmatch(folder.name)):
            continue
        epoch = int(match[1]) if match[1] else None
        if epoch is not None:
            kind, adapter = "epoch", run / "sft" / f"epoch_{epoch}"
        elif folder.name.endswith("_sft"):
            kind, adapter = "pre_grpo", Path(metadata.get("warm_start_adapter") or run / "sft_adapter")
        else:
            kind, adapter = "final", run / "final_adapter"
        stage = "grpo" if kind == "final" and mode_has_grpo(metadata) else "sft"
        if metadata["mode"] == "base":
            stage = "base"
        checkpoints.append((kind, epoch, folder, adapter if adapter.is_dir() else None, stage, {}))
    for stage in ("sft", "grpo"):
        history = run / stage / "checkpoint_history.json"
        if history.is_file():
            records = read_json(history)
            for record in records:
                adapter = run / record["adapter"]
                folder = run / stage / "checkpoint_evaluations" / f"step_{record['step']}"
                checkpoints.append(("step", record.get("epoch"), folder, adapter, stage, record))
            if records:
                for index, entry in enumerate(checkpoints):
                    if entry[0] == "final" and entry[4] == stage:
                        checkpoints[index] = (*entry[:-1], records[-1])
    if not checkpoints:
        if metadata.get("status") == "completed":
            raise ValueError(f"No saved {split} metrics in {run}")
        checkpoints.append(("not_scored", None, None, None, metadata["mode"], {}))
    kind_order = {"epoch": 0, "pre_grpo": 1, "step": 2, "final": 3, "not_scored": 4}
    checkpoints.sort(key=lambda checkpoint: (kind_order[checkpoint[0]], checkpoint[4], checkpoint[1] or 0))
    return run, metadata, config, split, checkpoints


def mode_has_grpo(metadata):
    return metadata["mode"] in {"grpo", "sft_grpo"}


def evaluation_protocol(metadata, config, split):
    data_split = "train" if split == "development" else split
    data_hash = metadata.get("data_sha256", {}).get(data_split)
    return (split, data_hash, config.get("model_revision"), config.get("precision"), config.get("prompt_template"))


def stage_epoch(run, stage, summary):
    if "epoch" in summary:
        return summary["epoch"]
    history_path = run / stage / "history.json"
    if history_path.is_file():
        return next((row["epoch"] for row in reversed(read_json(history_path)) if "epoch" in row), None)
    return None


def warm_start_summary(metadata):
    source = metadata.get("warm_start_adapter")
    if not source:
        return {}
    adapter = Path(source)
    for parent in adapter.parents:
        metadata_path = parent / "metadata.json"
        if metadata_path.is_file():
            summary = read_json(metadata_path).get("stages", {}).get("sft", {})
            history_path = parent / "sft" / "checkpoint_history.json"
            if history_path.is_file():
                history = read_json(history_path)
                checkpoint = adapter
                if adapter.name == "best_adapter" and summary.get("best_checkpoint"):
                    checkpoint = parent / summary["best_checkpoint"]
                row = next((row for row in history if parent / row["adapter"] == checkpoint), None)
                if row:
                    return {"steps": row["step"], "epoch": row["epoch"]}
            if adapter.name == "final_adapter":
                return summary
            if match := re.fullmatch(r"epoch_([0-9]+)", adapter.name):
                epoch = int(match[1])
                return {"epoch": epoch, "steps": epoch_checkpoint_step(parent, summary, epoch)}
            return {}
    return {}


def epoch_checkpoint_step(run, summary, epoch):
    history_path = run / "sft" / "history.json"
    if history_path.is_file():
        for row in read_json(history_path):
            if row.get("epoch") == epoch and "step" in row:
                return row["step"]
    total_epochs, total_steps = summary.get("epoch"), summary.get("steps")
    if total_epochs and total_steps and total_steps % total_epochs == 0:
        return int(total_steps / total_epochs * epoch)
    return None


def comparison_rows(runs):
    base_by_protocol = {}
    for _, metadata, config, split, checkpoints in runs:
        if metadata["mode"] == "base" and not metadata.get("smoke"):
            base_by_protocol.setdefault(evaluation_protocol(metadata, config, split), checkpoints[-1][2])

    for run, metadata, config, split, checkpoints in runs:
        stages = metadata.get("stages", {})
        mode = metadata["mode"]
        grpo = weighted_grpo_metrics(run / "grpo" / "history.json", config)
        sft_summary = stages.get("sft") or warm_start_summary(metadata)
        before_grpo = next((entry[2] for entry in checkpoints if entry[0] == "pre_grpo"), None)
        protocol = evaluation_protocol(metadata, config, split)
        for kind, epoch, folder, adapter, stage, record in checkpoints:
            metrics = read_json(folder / "metrics.json") if folder and (folder / "metrics.json").is_file() else {}
            train_metrics = record.get("train", {})
            full_train = run / "training_full" / "metrics.json"
            if kind == "final" and full_train.is_file():
                train_metrics = read_json(full_train)
            summary = stages.get(stage, {})
            invalid = metrics.get("invalid_predictions")
            if epoch is None:
                epoch = sft_summary.get("epoch") if kind == "pre_grpo" else stage_epoch(run, stage, summary)
                if epoch is None and kind == "pre_grpo" and adapter:
                    if match := re.fullmatch(r"epoch_([0-9]+)", adapter.name):
                        epoch = int(match[1])
            sft, grpo_args, lora = (config.get(key, {}) for key in ("sft", "grpo", "lora"))
            best_checkpoint = summary.get("best_checkpoint")
            evaluated_adapter = run / record["adapter"] if record else adapter
            stage_record = record or summary
            reported_sft_epoch = sft_summary.get("epoch")
            reported_sft_steps = sft_summary.get("steps")
            if stage == "sft" and record:
                reported_sft_epoch, reported_sft_steps = record["epoch"], record["step"]
            elif kind == "epoch":
                reported_sft_epoch = epoch
                reported_sft_steps = epoch_checkpoint_step(run, sft_summary, epoch)
            result = {
                "run": run.name,
                "run_dir": str(run),
                "status": metadata.get("status"),
                "mode": mode,
                "split": split,
                "smoke": metadata.get("smoke", False),
                "research_only": metadata.get("research_only", config.get("research_only", False)),
                "checkpoint_kind": kind,
                "stage": stage,
                "checkpoint_step": record.get("step", reported_sft_steps if stage == "sft" else summary.get("steps")),
                "is_best_checkpoint": bool(best_checkpoint and evaluated_adapter == run / best_checkpoint),
                "epoch": epoch,
                "checkpoint": str(adapter) if adapter else None,
                "metrics_dir": str(folder) if metrics else None,
                "seed": config.get("seed"),
                "stage_seed": config.get(stage, {}).get("seed"),
                "trainable_parameters": metadata.get("trainable_parameters"),
                "examples": metrics.get("examples"),
                "accuracy": metrics.get("accuracy"),
                **{name + "_accuracy": metrics.get("accuracy_by_difficulty", {}).get(name) for name in DIFFICULTIES},
                "invalid_predictions": invalid,
                "invalid_rate": invalid / metrics["examples"] if invalid is not None and metrics.get("examples") else None,
                "format_compliance_rate": metrics.get("format_compliance_rate"),
                "average_completion_tokens": metrics.get("average_completion_tokens"),
                "inference_seconds": metrics.get("inference_seconds"),
                "stage_training_seconds": summary.get("training_seconds"),
                "stage_peak_cuda_allocated_bytes": stage_record.get("peak_cuda_allocated_bytes"),
                "stage_steps": summary.get("steps"),
                "lora_update_l2": summary.get("lora_update_l2"),
                "lora_update_relative_l2": summary.get("lora_update_relative_l2"),
                "reference_policy": metadata.get("reference_policy") if stage == "grpo" else None,
                "rank": lora.get("r") if mode != "base" else None,
                "alpha": lora.get("lora_alpha") if mode != "base" else None,
                "target_modules": " ".join(lora.get("target_modules", [])) if mode != "base" else None,
                "sft_lr": sft.get("learning_rate") if mode in {"sft", "sft_grpo"} else None,
                "sft_epochs_configured": sft.get("num_train_epochs") if mode in {"sft", "sft_grpo"} else None,
                "sft_epochs_observed": reported_sft_epoch,
                "sft_steps": reported_sft_steps,
                "sft_scheduler": sft.get("lr_scheduler_type") if mode in {"sft", "sft_grpo"} else None,
                "sft_microbatch": sft.get("per_device_train_batch_size") if mode in {"sft", "sft_grpo"} else None,
                "sft_curriculum": sft.get("curriculum") if mode in {"sft", "sft_grpo"} else None,
                "sft_supervision": sft.get("supervision", "final") if mode in {"sft", "sft_grpo"} else None,
                "sft_derived_subproblems": sft.get("derived_subproblems", False) if mode in {"sft", "sft_grpo"} else None,
                "grpo_lr": grpo_args.get("learning_rate") if mode_has_grpo(metadata) else None,
                "grpo_steps": record.get("step", summary.get("steps")) if stage == "grpo" else None,
                "group_size": grpo_args.get("num_generations") if mode_has_grpo(metadata) else None,
                "temperature": grpo_args.get("temperature") if mode_has_grpo(metadata) else None,
                "top_p": grpo_args.get("top_p") if mode_has_grpo(metadata) else None,
                "beta": grpo_args.get("beta") if mode_has_grpo(metadata) else None,
                "loss_type": grpo_args.get("loss_type") if mode_has_grpo(metadata) else None,
                **{f"grpo_{key}": grpo_args.get(key) if mode_has_grpo(metadata) else None for key in (
                    "reward", "scale_rewards", "curriculum", "num_iterations",
                    "per_device_train_batch_size", "gradient_accumulation_steps",
                )},
                "train_eval_examples": train_metrics.get("examples"),
                "train_accuracy": train_metrics.get("accuracy"),
                "train_heldout_gap": train_metrics["accuracy"] - metrics["accuracy"] if train_metrics and metrics else None,
                **{f"train_{name}_accuracy": train_metrics.get("accuracy_by_difficulty", {}).get(name)
                   for name in DIFFICULTIES},
                "checkpoint_loss": record.get("loss"),
                "checkpoint_learning_rate": record.get("learning_rate"),
                "checkpoint_grad_norm": record.get("grad_norm"),
                **{field: stage_record.get(field) for field in (
                    "elapsed_stage_seconds", "training_examples_seen", "training_tokens_seen",
                    "generated_completion_tokens", "generated_completions", "prompt_groups", "informative_groups",
                    "optimization_completions", "optimization_tokens",
                )},
                "error": metadata.get("error"),
                **(grpo if stage == "grpo" and kind == "final" else dict.fromkeys(GRPO_FIELDS)),
                **dict.fromkeys(PAIR_FIELDS),
                **{f"{name}_{field}": None for name in DIFFICULTIES for field in ("wins", "losses")},
            }
            reference = before_grpo if stage == "grpo" and mode == "sft_grpo" else base_by_protocol.get(protocol)
            if reference and metrics and reference != folder and not metadata.get("smoke"):
                result.update(paired_result(reference, folder))
                for name in DIFFICULTIES:
                    paired = paired_result(reference, folder, difficulty=name)
                    result[f"{name}_wins"] = paired["paired_wins"]
                    result[f"{name}_losses"] = paired["paired_losses"]
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Named run directories, including the matching frozen base when available.")
    parser.add_argument("--output", type=Path, required=True, help="Destination CSV.")
    cli = parser.parse_args()
    try:
        rows = list(comparison_rows([read_run(run) for run in cli.runs]))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    with cli.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} checkpoint rows to {cli.output}")


if __name__ == "__main__":
    main()
