"""Summarize actual research GRPO rollouts, stratified by problem difficulty."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import StatisticsError, correlation, fmean, median, variance

import yaml

from arithmetic_traces import build_trace
from data import DIFFICULTIES


CHANNELS = {
    "outcome": "correct_answer_rate",
    "process": "process_reward",
    "combined": "combined_reward",
    "advantage": "advantage",
}
LENGTH_BINS = ((0, 16), (17, 32), (33, 64), (65, 128))


@lru_cache(maxsize=4096)
def problem_structure(expression, answer):
    trace = build_trace(expression, answer)
    return len(trace.steps), " ".join(step.operator for step in trace.steps), trace.parenthesis_depth


def group_channel(samples, field):
    values = [sample.get(field) for sample in samples]
    if all(value is None for value in values):
        return None
    if any(not isinstance(value, (int, float)) or not isfinite(value) for value in values):
        raise ValueError(f"Missing or nonfinite values in rollout channel {field!r}.")
    return values


def groups_from_batch(batch, run):
    size = batch["group_size"]
    samples = batch["samples"]
    if size < 2 or not samples or len(samples) % size:
        raise ValueError("Rollout audit must contain complete groups with at least two members.")
    if any(not isinstance(sample["completion_tokens"], int) or sample["completion_tokens"] < 0 for sample in samples):
        raise ValueError("Rollout token counts must be nonnegative integers.")

    groups = []
    for offset in range(0, len(samples), size):
        members = samples[offset : offset + size]
        identity = {field: members[0][field] for field in ("question_id", "expression", "difficulty", "answer")}
        if any(any(sample[field] != value for field, value in identity.items()) for sample in members[1:]):
            raise ValueError(f"Rollout batch {batch['batch']} mixes questions within a group.")
        if identity["difficulty"] not in DIFFICULTIES:
            raise ValueError(f"Unexpected difficulty: {identity['difficulty']!r}")
        channels = {key: group_channel(members, field) for key, field in CHANNELS.items()}
        outcome = channels["outcome"]
        advantages = channels["advantage"]
        if outcome is None or set(outcome) - {0, 1} or advantages is None:
            raise ValueError("Expected binary outcome scores and native advantages for every completion.")

        metrics = {}
        for key, values in channels.items():
            metrics[f"{key}_mean"] = fmean(values) if values is not None else None
            metrics[f"{key}_variance"] = variance(values) if values is not None else None
            metrics[f"{key}_mixed"] = min(values) != max(values) if values is not None else None
        all_wrong = not any(outcome)
        process_mixed = metrics["process_mixed"]
        steps, operators, depth = problem_structure(identity["expression"], identity["answer"])
        groups.append({
            "run": run, "batch": batch["batch"], "optimizer_step": batch["optimizer_step"],
            "group_in_batch": offset // size + 1, "group_size": size, **identity,
            "calculation_steps": steps, "operator_execution_order": operators, "parenthesis_depth": depth,
            **metrics, "all_wrong": all_wrong, "all_correct": all(outcome),
            "nonzero_advantage": any(value != 0 for value in advantages),
            "positive_and_negative_advantage": min(advantages) < 0 < max(advantages),
            "advantage_min": min(advantages), "advantage_max": max(advantages),
            "outcome_and_process_mixed": metrics["outcome_mixed"] and process_mixed if process_mixed is not None else None,
            "all_wrong_process_signal": all_wrong and process_mixed if process_mixed is not None else None,
            "samples": members,
        })
    return groups


def read_run(run):
    configuration = run / "resolved_config.yaml"
    config = (yaml.safe_load(configuration.read_text(encoding="utf-8")) or {}) if configuration.is_file() else {}
    grpo = config.get("grpo", {})
    audit = run / "grpo" / "rollouts.jsonl"
    groups = []
    generated_tokens = 0
    last_batch = 0
    previous_step = 0
    with audit.open(encoding="utf-8") as handle:
        for line in handle:
            batch = json.loads(line)
            if batch["batch"] != last_batch + 1 or batch["optimizer_step"] < previous_step:
                raise ValueError(f"Missing, repeated, or out-of-order audit batch in {audit}.")
            last_batch = batch["batch"]
            previous_step = batch["optimizer_step"]
            groups.extend(groups_from_batch(batch, run.name))
            generated_tokens += batch["generated_tokens"]
    if not groups:
        raise ValueError(f"No rollout groups recorded in {audit}.")
    return groups, grpo.get("seed", config.get("seed")), grpo.get("reward"), grpo.get("max_completion_length"), generated_tokens


def rate(count, denominator):
    return count / denominator if denominator else None


def summarize(groups, seed, objective, cap, total_generated_tokens, difficulty):
    samples = [sample for group in groups for sample in group["samples"]]
    lengths = sorted(sample["completion_tokens"] for sample in samples)
    correct = sum(sample["correct_answer_rate"] for sample in samples)
    all_wrong = sum(group["all_wrong"] for group in groups)
    nonzero_advantage = sum(group["nonzero_advantage"] for group in groups)
    clean_format = group_channel(samples, "format_compliance_rate")
    truncated = [sample.get("truncated") for sample in samples]
    known_truncation = [value for value in truncated if isinstance(value, bool)]
    lengths_include_eos = sum(lengths)
    counts = {
        "run": groups[0]["run"], "seed": seed, "objective": objective, "difficulty": difficulty,
        "optimizer_step_first": min(group["optimizer_step"] for group in groups),
        "optimizer_step_last": max(group["optimizer_step"] for group in groups),
        "batches": len({group["batch"] for group in groups}), "groups": len(groups), "completions": len(samples),
        "generated_tokens_batch_counters": total_generated_tokens if difficulty == "overall" else None,
        "tokens_from_logged_completion_lengths": lengths_include_eos,
        "max_completion_length": cap, "correct_completions": int(correct),
        "correct_completion_rate": correct / len(samples),
        "format_compliance_rate": fmean(clean_format) if clean_format is not None else None,
        "mean_completion_tokens": fmean(lengths), "median_completion_tokens": median(lengths),
        **{f"p{quantile}_completion_tokens": lengths[ceil(quantile / 100 * len(lengths)) - 1]
           for quantile in (90, 95, 99)},
        "at_length_cap": sum(length >= cap for length in lengths) if cap is not None else None,
        "samples_with_truncation_flag": len(known_truncation), "truncated": sum(known_truncation) if known_truncation else None,
        "truncation_rate": fmean(known_truncation) if len(known_truncation) == len(samples) else None,
        "tokens_per_correct_completion_including_failed_attempts": rate(lengths_include_eos, correct),
        "all_correct_groups": sum(group["all_correct"] for group in groups), "all_wrong_groups": all_wrong,
        "groups_with_nonzero_advantage": nonzero_advantage,
        "groups_with_both_positive_and_negative_advantage": sum(group["positive_and_negative_advantage"] for group in groups),
        "zero_advantage_group_fraction": 1 - nonzero_advantage / len(groups),
        "all_wrong_groups_with_nonzero_advantage": sum(group["all_wrong"] and group["nonzero_advantage"] for group in groups),
        "fraction_of_samples_with_nonzero_advantage": fmean(sample["advantage"] != 0 for sample in samples),
        "mean_absolute_advantage": fmean(abs(sample["advantage"]) for sample in samples),
    }
    for channel in CHANNELS:
        measured = [group for group in groups if group[f"{channel}_mixed"] is not None]
        informatives = sum(group[f"{channel}_mixed"] for group in measured)
        counts.update({
            f"{channel}_measured_groups": len(measured),
            f"{channel}_informative_groups": informatives if measured else None,
            f"{channel}_informative_group_fraction": rate(informatives, len(measured)),
            f"{channel}_mean_within_group_variance": (
                fmean(group[f"{channel}_variance"] for group in measured) if measured else None
            ),
        })
    audited_process = [group for group in groups if group["process_mixed"] is not None]
    if audited_process:
        informative_wrong = sum(group["all_wrong_process_signal"] for group in audited_process)
        counts["all_wrong_groups_with_process_signal"] = informative_wrong
        counts["all_wrong_process_signal_fraction"] = rate(informative_wrong, sum(group["all_wrong"] for group in audited_process))
        counts["groups_with_both_outcome_and_process_variance"] = sum(group["outcome_and_process_mixed"] for group in audited_process)
        measured_samples = [sample for group in audited_process for sample in group["samples"]]
        counts["wrong_final_completions_with_full_process"] = sum(
            sample["process_reward"] == 1 and not sample["correct_answer_rate"] for sample in measured_samples
        )
        counts["wrong_final_completions_with_any_process"] = sum(
            sample["process_reward"] > 0 and not sample["correct_answer_rate"] for sample in measured_samples
        )
        try:
            pearson = correlation(
                [sample["process_reward"] for sample in measured_samples],
                [sample["correct_answer_rate"] for sample in measured_samples],
            )
        except StatisticsError:
            pearson = None
        counts["process_outcome_pearson"] = pearson
    else:
        for field in ("all_wrong_groups_with_process_signal", "all_wrong_process_signal_fraction",
                      "groups_with_both_outcome_and_process_variance", "wrong_final_completions_with_full_process",
                      "wrong_final_completions_with_any_process", "process_outcome_pearson"):
            counts[field] = None

    length_rows = []
    for low, high in LENGTH_BINS:
        bucket = [sample for sample in samples if low <= sample["completion_tokens"] <= high]
        successes = sum(sample["correct_answer_rate"] for sample in bucket)
        length_rows.append({
            "run": counts["run"], "difficulty": difficulty, "length_range": f"{low}-{high}",
            "completions": len(bucket), "correct": int(successes), "accuracy": rate(successes, len(bucket)),
        })
    return counts, length_rows


def representative_groups(groups, maximum=2):
    categories = (
        ("all_wrong_with_process_and_advantage", lambda g: g["all_wrong_process_signal"] and g["nonzero_advantage"]),
        ("all_wrong_with_process_without_advantage", lambda g: g["all_wrong_process_signal"] and not g["nonzero_advantage"]),
        ("mixed_outcome_without_process_signal", lambda g: g["outcome_mixed"] and g["process_mixed"] is False),
        ("all_correct_with_process_signal", lambda g: g["all_correct"] and g["process_mixed"]),
        ("correct_trace_with_wrong_final", lambda g: any(
            sample.get("process_reward") == 1 and not sample["correct_answer_rate"] for sample in g["samples"]
        )),
        ("all_wrong_without_advantage", lambda g: g["all_wrong"] and not g["nonzero_advantage"]),
    )
    examples = []
    for difficulty in DIFFICULTIES:
        stratum = [group for group in groups if group["difficulty"] == difficulty]
        for label, predicate in categories:
            matches = [group for group in stratum if predicate(group)]
            examples.extend({"category": label, **group} for group in matches[:maximum])
    return examples


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Research run directories containing grpo/rollouts.jsonl.")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    summaries, structures, individual, lengths, examples = [], [], [], [], []
    for run in args.runs:
        groups, seed, objective, cap, total_tokens = read_run(run)
        for difficulty in ("overall", *DIFFICULTIES):
            subset = groups if difficulty == "overall" else [group for group in groups if group["difficulty"] == difficulty]
            if subset:
                summary, lengths_by_accuracy = summarize(subset, seed, objective, cap, total_tokens, difficulty)
                summaries.append(summary)
                lengths.extend(lengths_by_accuracy)
        by_structure = defaultdict(list)
        structural_fields = ("difficulty", "calculation_steps", "operator_execution_order", "parenthesis_depth")
        for group in groups:
            by_structure[tuple(group[field] for field in structural_fields)].append(group)
        for structure, subset in sorted(by_structure.items()):
            summary, _ = summarize(subset, seed, objective, cap, total_tokens, structure[0])
            structures.append({**summary, **dict(zip(structural_fields, structure, strict=True))})
        individual.extend({key: value for key, value in group.items() if key != "samples"} for group in groups)
        examples.extend(representative_groups(groups))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "summary.csv", summaries)
    write_csv(args.out_dir / "by_structure.csv", structures)
    write_csv(args.out_dir / "groups.csv", individual)
    write_csv(args.out_dir / "length_accuracy.csv", lengths)
    (args.out_dir / "representative_groups.json").write_text(
        json.dumps(examples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print(f"Summarized {len(individual):,} rollout groups across {len(args.runs)} run(s) in {args.out_dir}")


if __name__ == "__main__":
    main()
