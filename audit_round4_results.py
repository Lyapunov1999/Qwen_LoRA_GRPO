"""Summarize scored Round 4 checkpoints and audit the predictions' visible calculations."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import pandas as pd
import yaml

from arithmetic_traces import build_trace, reasoning_lines
from audit_round4 import grouped_scores, label_records, structure
from data import DATA_DIR, DIFFICULTIES, load_split, split_development
from diagnose import read_predictions, write_csv
from evaluate import MAX_NEW_TOKENS
from process_reward import MATH_TOKEN, PROCESS_STYLES, score_components


EQUATION = re.compile(
    r"(?:(?:First|Then),\s+(?:add|subtract|multiply|divide):\s*)?"
    r"([+-]?[0-9]{1,16})\s*([+*/-])\s*([+-]?[0-9]{1,16})\s*=\s*([+-]?[0-9]{1,16})\.?"
)
GLYPHS = str.maketrans({"×": "*", "÷": "/", "−": "-"})
ABSENT = (None, None, None, None)
FEATURES = ("difficulty", "shape", "computation_steps", "operator_order", "has_carry", "has_borrow",
            "max_intermediate_digits", "answer_digits", "precedence_case", "has_two_digit_times_two_digit",
            "completion_length_bin")


def parse_equation(text):
    match = EQUATION.fullmatch(text.translate(GLYPHS).strip())
    if not match:
        return ABSENT
    left, op, right, answer = match.groups()
    return int(left), op, int(right), int(answer)


def has_operands(equation, left, operator, right):
    a, op, b, _ = equation
    return op == operator and ((a, b) == (left, right) or (operator in {"+", "*"} and (b, a) == (left, right)))


def locally_correct(equation):
    left, op, right, answer = equation
    if op is None or (op == "/" and right == 0):
        return None
    return build_trace(f"{left} {op} {right}").result == answer


def inspect_decomposition(step, body):
    """Inspect direct equations or the mode's place-value product and sum plan."""
    first = parse_equation(body[0]) if body else ABSENT
    result = {"consumed": 1, "grounded": False, "arithmetic": None, "value": None,
              "issue": "missing_or_unrecognized_operation",
              "partial_lines": 0, "locally_correct_partials": 0, "merge_lines": 0, "locally_correct_merges": 0,
              "linked_merges": 0}
    if has_operands(first, step.left, step.operator, step.right):
        correct = locally_correct(first)
        return {**result, "grounded": True, "arithmetic": correct, "value": first[-1],
                "issue": None if correct else "wrong_direct_arithmetic"}
    expected = reasoning_lines(build_trace(step.expression), "decompose")
    if len(expected) == 1:
        return result

    # For k nonzero place-value factors the plan has k products and k-1 running sums.
    count = (len(expected) + 1) // 2
    if len(body) < len(expected):
        return {**result, "consumed": len(body), "issue": "missing_place_value_lines"}
    claimed = [parse_equation(text) for text in body[:len(expected)]]
    gold = [parse_equation(text) for text in expected]
    linked_partials = [
        has_operands(equation, reference[0], reference[1], reference[2])
        for equation, reference in zip(claimed[:count], gold[:count], strict=True)
    ]
    correct_partials = [locally_correct(equation) is True for equation in claimed[:count]]
    accumulator = claimed[0][-1]
    linked_merges, correct_merges = [], []
    for equation, part in zip(claimed[count:], claimed[1:count], strict=True):
        linked_merges.append(
            accumulator is not None and part[-1] is not None and has_operands(equation, accumulator, "+", part[-1])
        )
        correct_merges.append(locally_correct(equation) is True)
        accumulator = equation[-1]
    grounded = all(linked_partials) and all(linked_merges)
    arithmetic = all(correct_partials) and all(correct_merges)
    if not all(linked_partials):
        issue = "unrecognized_place_value_rewrite"
    elif not all(correct_partials):
        issue = "wrong_partial_product"
    elif not all(linked_merges):
        issue = "sum_not_grounded_in_claimed_products"
    elif not all(correct_merges):
        issue = "wrong_partial_sum"
    else:
        issue = None
    return {"consumed": len(expected), "grounded": grounded, "arithmetic": arithmetic, "value": accumulator,
            "issue": issue, "partial_lines": count, "locally_correct_partials": sum(correct_partials),
            "merge_lines": count - 1, "locally_correct_merges": sum(correct_merges), "linked_merges": sum(linked_merges)}


def forwarded_step(step, intermediate, shape):
    left, right = (step.left, intermediate) if shape == "n + n * n" else (intermediate, step.right)
    trace = build_trace(f"{left} {step.operator} {right}")
    return trace.steps[0]


def analyze_decomposition(row, trace, body, state):
    first = inspect_decomposition(trace.steps[0], body)
    first_correct = first["grounded"] and first["value"] == trace.steps[0].result and first["arithmetic"]
    state.update(first_grounded=first["grounded"], first_local_arithmetic=first["arithmetic"], first_correct=bool(first_correct))
    segments = [first]
    category = f'first_{first["issue"]}' if first["issue"] else None
    if len(trace.steps) == 2:
        second_body = body[first["consumed"]:]
        previous = first["value"] if first["grounded"] else None
        effective_step = forwarded_step(trace.steps[1], previous, row["shape"]) if previous is not None else trace.steps[1]
        second = inspect_decomposition(effective_step, second_body)
        forwarded = previous is not None and second["grounded"]
        from_gold = effective_step == trace.steps[1]
        if not from_gold and not second["grounded"]:
            plausible = inspect_decomposition(trace.steps[1], second_body)
            if plausible["grounded"]:
                from_gold = True
                second = plausible
        state.update(
            second_grounded_gold=from_gold and second["grounded"],
            second_uses_generated_intermediate=forwarded,
            second_local_arithmetic=second["arithmetic"],
            second_mathematics_correct=from_gold and second["grounded"] and second["arithmetic"] is True,
        )
        segments.append(second)
        if category is None and second["issue"]:
            category = f'second_{second["issue"]}'
    for key in ("partial_lines", "locally_correct_partials", "merge_lines", "locally_correct_merges", "linked_merges"):
        state[f"decomposition_{key}"] = sum(part[key] for part in segments)
    if state["truncated"]:
        category = "truncated"
    if category is None:
        if len(body) != sum(part["consumed"] for part in segments):
            category = "extra_calculation_text"
        elif not state["has_terminal_answer"]:
            category = "invalid_terminal_format"
        elif row["parsed_answer"] != segments[-1]["value"]:
            category = "correct_calculation_but_wrong_terminal_copy"
        else:
            category = "fully_correct_decomposed_trace"
    state["category"] = category
    return state


def analyze_traces(row, trace, configured_style):
    completion = row["completion"]
    cut_off = row.get("truncated") == "True" or row["completion_tokens"] >= MAX_NEW_TOKENS
    style = {"easy": "final", "medium": "steps", "hard": "decompose"}[row["difficulty"]] if configured_style == "mixed" else configured_style
    components = score_components(
        completion, row["expression"], int(row["answer"]), style,
        difficulty=row["difficulty"], truncated=cut_off,
    ) if style in PROCESS_STYLES else None
    body = [line.strip() for line in completion.splitlines()
            if line.strip() and not line.lstrip().startswith("FINAL:")]
    literal = reasoning_lines(trace, style)
    literal_prefix = 0
    for claimed, target in zip(body, literal):
        if MATH_TOKEN.findall(claimed.translate(GLYPHS)) != MATH_TOKEN.findall(target.translate(GLYPHS)):
            break
        literal_prefix += 1
    echo = int(style == "simplify" and bool(literal))
    complete_literal = (len(literal) > echo and len(body) == len(literal) == literal_prefix
                        and not cut_off and row["parsed_answer"] is not None)
    state = {
        "style": style, "truncated": cut_off, "has_terminal_answer": row["parsed_answer"] is not None,
        "expected_trace_lines": components.expected_steps if components is not None else None,
        "verified_prefix_lines": components.verified_steps if components is not None else None,
        "literal_trace_lines": len(literal) - echo,
        "literal_prefix_lines": max(0, literal_prefix - echo),
        "literal_complete": complete_literal,
        "first_grounded": None, "first_local_arithmetic": None, "first_correct": None,
        "second_grounded_gold": None, "second_uses_generated_intermediate": None,
        "second_local_arithmetic": None, "second_mathematics_correct": None,
        "decomposition_partial_lines": None, "decomposition_locally_correct_partials": None,
        "decomposition_merge_lines": None, "decomposition_locally_correct_merges": None,
        "decomposition_linked_merges": None,
        "category": "not_an_explicit_equation_trace",
    }
    if style == "decompose":
        return analyze_decomposition(row, trace, body, state)
    if style not in {"steps", "natural"}:
        if components:
            state["category"] = (
                "canonical_full" if components.expected_steps and components.process == 1 else "not_full_canonical"
            )
        return state

    first_eq = parse_equation(body[0]) if body else ABSENT
    first = trace.steps[0]
    grounded_first = has_operands(first_eq, first.left, first.operator, first.right)
    first_ok = grounded_first and first_eq[-1] == first.result
    state.update(first_grounded=grounded_first, first_local_arithmetic=locally_correct(first_eq), first_correct=first_ok)
    last_eq = first_eq
    if len(trace.steps) == 2:
        second_eq = parse_equation(body[1]) if len(body) > 1 else ABSENT
        second = trace.steps[1]
        second_gold = has_operands(second_eq, second.left, second.operator, second.right)
        previous = first_eq[-1]
        linked_operands = (second.left, previous) if row["shape"] == "n + n * n" else (previous, second.right)
        uses_previous = grounded_first and has_operands(second_eq, linked_operands[0], second.operator, linked_operands[1])
        second_local = locally_correct(second_eq)
        state.update(second_grounded_gold=second_gold, second_uses_generated_intermediate=uses_previous,
                     second_local_arithmetic=second_local, second_mathematics_correct=second_gold and second_local is True)
        last_eq = second_eq
    if cut_off:
        category = "truncated"
    elif first_eq == ABSENT:
        category = "first_missing_or_unparsed"
    elif not grounded_first:
        category = "wrong_first_operands_or_order"
    elif not first_ok:
        if state["second_uses_generated_intermediate"] and state["second_local_arithmetic"]:
            category = "wrong_first_value_forwarded_consistently"
        elif state["second_mathematics_correct"]:
            category = "wrong_first_value_then_recovered"
        else:
            category = "wrong_first_arithmetic"
    elif len(trace.steps) == 2 and last_eq == ABSENT:
        category = "second_missing_or_unparsed"
    elif len(trace.steps) == 2 and not state["second_grounded_gold"]:
        category = "second_operands_or_forwarding_error"
    elif len(trace.steps) == 2 and not state["second_local_arithmetic"]:
        category = "wrong_second_arithmetic"
    elif len(body) != len(trace.steps):
        category = "extra_calculation_text"
    elif not state["has_terminal_answer"]:
        category = "invalid_terminal_format"
    elif row["parsed_answer"] != last_eq[-1]:
        category = "correct_calculation_but_wrong_terminal_copy"
    else:
        category = "fully_correct_eq_trace"
    state["category"] = category
    return state


def checkpoint_files(run, metadata, config):
    """Yield (stage, step, epoch, split_hint, prediction path, budget) for saved predictions."""
    for stage in ("sft", "grpo"):
        summary = metadata["stages"].get(stage, {})
        records = run / stage / "checkpoint_history.json"
        history = []
        if records.is_file():
            history = json.loads(records.read_text(encoding="utf-8"))
            for checkpoint in history:
                step = checkpoint["step"]
                at = run / stage / "checkpoint_evaluations" / f"step_{step}"
                for hint, folder in ((metadata["evaluation_split"], at), ("training", at / "train")):
                    if (folder / "predictions.csv").is_file():
                        yield stage, step, checkpoint["epoch"], hint, folder / "predictions.csv", checkpoint
        if stage == "sft":
            # Warm start comparisons live beside the final GRPO metrics, not under a GRPO step.
            baseline = run / f"{metadata['evaluation_split']}_sft" / "predictions.csv"
            if baseline.is_file():
                yield "sft_start", None, None, metadata["evaluation_split"], baseline, {}
        if not summary:
            continue
        stages = ("sft", "grpo") if config["mode"] == "sft_grpo" else (config["mode"],)
        if stage == stages[-1]:
            for split in (metadata["evaluation_split"], "train", "training_full", "train_full"):
                recorded = run / split / "predictions.csv"
                if recorded.is_file():
                    step = summary["steps"]
                    latest = next((record for record in reversed(history) if record["step"] == step), {})
                    yield stage, step, summary.get("epoch", latest.get("epoch")), split, recorded, summary


def lengths(rows):
    tokens = pd.Series([row["completion_tokens"] for row in rows], dtype=float)
    correct = sum(row["correct"] for row in rows)
    capped = sum(row.get("truncated") == "True" or row["completion_tokens"] >= MAX_NEW_TOKENS for row in rows)
    return {
        "mean_tokens": tokens.mean(), "median_tokens": tokens.median(),
        "p90_tokens": tokens.quantile(0.90), "p95_tokens": tokens.quantile(0.95), "p99_tokens": tokens.quantile(0.99),
        "capped": capped, "truncation_rate": capped / len(rows),
        "invalid": sum(row["parsed_answer"] is None for row in rows),
        "tokens_per_correct": tokens.sum() / correct if correct else None,
    }


def summarize_traces(rows):
    counts = {
        "examples": len(rows), "outcome_correct": sum(row["correct"] for row in rows),
        "strict_full_trace": sum(row["literal_complete"] for row in rows),
        "strict_trace_examples": sum(bool(row["literal_trace_lines"]) for row in rows),
        "process_full_trace": sum(
            bool(row["expected_trace_lines"]) and row["expected_trace_lines"] == row["verified_prefix_lines"]
            for row in rows
        ),
        "process_trace_examples": sum(bool(row["expected_trace_lines"]) for row in rows),
        "first_grounded": sum(row["first_grounded"] is True for row in rows),
        "first_correct": sum(row["first_correct"] is True for row in rows),
        "equation_trace_examples": sum(row["first_correct"] is not None for row in rows),
        "two_step_equation_examples": sum(row["second_grounded_gold"] is not None for row in rows),
        "second_uses_generated_intermediate": sum(row["second_uses_generated_intermediate"] is True for row in rows),
        "second_local_arithmetic": sum(row["second_local_arithmetic"] is True for row in rows),
        "second_mathematics_correct": sum(row["second_mathematics_correct"] is True for row in rows),
        "fully_correct_eq_trace": sum(row["category"] == "fully_correct_eq_trace" for row in rows),
        "fully_correct_decomposed_trace": sum(row["category"] == "fully_correct_decomposed_trace" for row in rows),
    }
    counts.update({
        key: sum(row[key] or 0 for row in rows) for key in ("decomposition_partial_lines",
                                                          "decomposition_locally_correct_partials",
                                                          "decomposition_merge_lines",
                                                          "decomposition_locally_correct_merges",
                                                          "decomposition_linked_merges")
    })
    return counts


def paired_changes(rows):
    original = {(row["run"], row["split"], row["id"]): row for row in rows if row["stage"] == "sft_start"}
    for row in rows:
        if row["stage"] != "grpo":
            continue
        before = original.get((row["run"], row["split"], row["id"]))
        if before is None or before["correct"] == row["correct"]:
            continue
        if (before["expression"], before["answer"]) != (row["expression"], row["answer"]):
            raise ValueError(f"Paired before/after input mismatch for {row['run']} / {row['id']}")
        yield {
            **{key: row[key] for key in ("run", "seed", "step", "split", "source", "id", "difficulty", "shape",
                                         "expression", "answer")},
            "change": "fixed" if row["correct"] else "regressed",
            "before_category": before["category"], "after_category": row["category"],
            "before_completion": before["completion"], "after_completion": row["completion"],
        }


def plot_sft_curves(rows, path, seed):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    groups = defaultdict(dict)
    for row in rows:
        if row["stage"] != "sft" or row["seed"] != seed or row["step"] is None:
            continue
        groups[row["split"], row["run"]][row["step"]] = row
    panels = [
        ("development", "step", "Development (120 supplied-train holdout questions)", "Optimizer steps"),
        ("development", "training_tokens_seen", "Development vs. processed input tokens", "Training tokens"),
        ("training_sample", "step", "Stratified fit sample (not full train)", "Optimizer steps"),
        ("validation", "step", "Formal validation split (research context)", "Optimizer steps"),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    runs = sorted({run for _, run in groups})
    colors = {run: plt.get_cmap("tab20")(index % 20) for index, run in enumerate(runs)}
    for axis, (split, x, title, xlabel) in zip(axes.flat, panels, strict=True):
        for (name, run), checkpoints in sorted(groups.items()):
            if name != split:
                continue
            values = sorted((row[x], row["accuracy"]) for row in checkpoints.values() if row.get(x) is not None)
            if values:
                axis.plot(*zip(*values), marker="o", linewidth=1.45, color=colors[run], label=run)
        if not axis.lines:
            axis.text(0.5, 0.5, "No archived measurements", transform=axis.transAxes, ha="center", va="center")
        axis.set(title=title, xlabel=xlabel, ylim=(0.42, 1.02), ylabel="Exact answer accuracy")
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", color="#ddd")
    handles = {}
    for axis in axes.flat:
        keys, labels = axis.get_legend_handles_labels()
        handles.update(zip(labels, keys, strict=True))
    if handles:
        figure.legend(list(handles.values()), list(handles), loc="outside lower center", ncols=3,
                      frameon=False, fontsize=8)
    figure.suptitle(f"Round 4 SFT · seed {seed}")
    figure.savefig(path, dpi=170)
    plt.close(figure)


def plot_confirmation(run_root, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    paired_path = run_root / "confirmation.csv"
    if paired_path.is_file():
        paired = pd.read_csv(paired_path)
        if len(paired) >= 3:
            figure, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), sharey=True, layout="constrained")
            low = paired[["sft_overall", "grpo_overall", "sft_hard", "grpo_hard"]].min().min()
            lower = max(0, (int(low * 20) - 1) / 20)
            for axis, statistic in zip(axes, ("overall", "hard"), strict=True):
                for row in paired.itertuples(index=False):
                    values = [getattr(row, f"{method}_{statistic}") for method in ("sft", "grpo")]
                    axis.plot([0, 1], values, marker="o", linewidth=1.6, label=f"Seed {row.seed}")
                axis.set(title=statistic.title(), xticks=[0, 1], xticklabels=["SFT start", "After GRPO"],
                         ylim=(lower, 1.015), xlim=(-0.25, 1.25))
                axis.yaxis.set_major_formatter(PercentFormatter(1))
                axis.spines[["right", "top"]].set_visible(False)
                axis.grid(axis="y", color="#ddd")
            axes[0].set_ylabel("Greedy exact accuracy")
            handles, labels = axes[0].get_legend_handles_labels()
            figure.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False)
            figure.suptitle("Locked validation · same questions and seeds · research only")
            figure.savefig(out_dir / "seed_paired_locked_validation.png", dpi=170)
            plt.close(figure)

    summary_path = run_root / "confirmation_summary.json"
    if not summary_path.is_file():
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    best = [run_root / summary[key] for key in ("best_research_sft", "best_research_grpo")]
    metric_paths = [[run / subset / "metrics.json" for subset in ("training_full", "validation")] for run in best]
    if not all(path.is_file() for pair in metric_paths for path in pair):
        return
    phases = []
    for label, run, pair in zip(("Best research SFT", "Best research GRPO"), best, metric_paths, strict=True):
        train, validation = (json.loads(path.read_text(encoding="utf-8")) for path in pair)
        if train["examples"] != 1800 or validation["examples"] != 300:
            raise ValueError("Full training and validation plots require complete 1,800 / 300 row evaluations")
        scores = [[m["accuracy"], *(m["accuracy_by_difficulty"][level] for level in DIFFICULTIES)]
                  for m in (train, validation)]
        phases.append((f"{label} · seed {run.name.rsplit('_s', 1)[-1]}", scores))
    low = min(score for _, scores in phases for series in scores for score in series)
    lower = max(0, (int(low * 20) - 1) / 20)
    y = list(range(4))
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharex=True, sharey=True, layout="constrained")
    for axis, (title, (train_scores, validation_scores)) in zip(axes, phases, strict=True):
        axis.hlines(y, train_scores, validation_scores, color="#94a3b8", linewidth=1.6, zorder=1)
        axis.scatter(train_scores, [value - 0.08 for value in y], marker="o", c="#0369a1",
                     s=38, label="Full training (1,800)", zorder=2)
        axis.scatter(validation_scores, [value + 0.08 for value in y], marker="D", c="#c2410c",
                     s=35, label="Locked validation (300)", zorder=3)
        axis.set(title=title, xlim=(lower, 1.012), xlabel="Greedy exact accuracy")
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="x", color="#ddd")
    axes[0].set_yticks(y, ["Overall", *(level.title() for level in DIFFICULTIES)])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    figure.suptitle("Full-data fitting vs. locked validation · research only")
    figure.savefig(out_dir / "full_train_vs_locked_validation.png", dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/round4"))
    parser.add_argument("--compare-run", type=Path, action="append", default=[],
                        help="Include a narrow archived control run without scanning its siblings.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--plot-seed", type=int, default=42)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train = load_split(args.data_dir, "train")
    validation = load_split(args.data_dir, "validation")
    fit, development = split_development(train)
    splits = {
        "training_full": set(train["id"]), "training_fit_full": set(fit["id"]),
        "development": set(development["id"]), "validation": set(validation["id"]),
    }
    references = {**label_records(train), **label_records(validation)}
    traces = {key: build_trace(row["expression"], int(row["answer"])) for key, row in references.items()}
    features = {key: structure(row["expression"], traces[key]) for key, row in references.items()}
    checkpoints, accuracy, trace_rows, trace_summaries, failures = [], [], [], [], []
    seen_files = set()
    metadata_files = [*sorted(args.runs_dir.glob("*/metadata.json")), *(run / "metadata.json" for run in args.compare_run)]
    for path in metadata_files:
        run = path.parent
        metadata = json.loads(path.read_text(encoding="utf-8"))
        resolved = run / "resolved_config.yaml"
        if metadata.get("smoke") or "stages" not in metadata or not resolved.is_file():
            continue
        config = yaml.safe_load(resolved.read_text(encoding="utf-8"))
        sft_settings = config.get("sft", {})
        style = sft_settings.get("supervision", "final")
        for stage, step, epoch, hint, predictions, budget in checkpoint_files(run, metadata, config):
            if predictions in seen_files:
                continue
            seen_files.add(predictions)
            rows = read_predictions(predictions, references)
            ids = {row["id"] for row in rows}
            split = next((name for name, expected in splits.items() if ids == expected), "training_sample")
            if hint in {"development", "validation"} and split != hint:
                raise ValueError(f"{predictions} does not contain the declared {hint} IDs")
            header = {"run": run.name, "stage": stage, "step": step, "epoch": epoch, "split": split,
                      "research_only": bool(metadata.get("research_only")), "seed": config["seed"],
                      "supervision": style, "derived_subproblems": sft_settings.get("derived_subproblems", False),
                      "reward": config.get("grpo", {}).get("reward") if stage == "grpo" else None,
                      "source": predictions.as_posix()}
            metrics = {
                name: budget.get(name) for name in (
                    "training_examples_seen", "training_tokens_seen", "generated_completions",
                    "generated_completion_tokens", "optimization_tokens", "elapsed_stage_seconds",
                    "peak_cuda_allocated_bytes", "prompt_groups", "informative_groups",
                )
            }
            for row in rows:
                row.update(features[row["id"]])
                row["completion_length_bin"] = next(
                    label for cap, label in ((8, "0–8"), (24, "9–24"), (40, "25–40"), (64, "41–64"),
                                             (MAX_NEW_TOKENS, "65–128"), (float("inf"), ">128"))
                    if row["completion_tokens"] <= cap
                )
            checkpoints.append({**header, **metrics, "examples": len(rows),
                                "correct": sum(row["correct"] for row in rows),
                                "accuracy": sum(row["correct"] for row in rows) / len(rows), **lengths(rows)})
            accuracy.extend({**header, **row} for row in grouped_scores(rows, FEATURES))
            if style == "final":
                continue
            analyzed = [
                {**{key: row[key] for key in (
                    "id", "difficulty", "shape", "expression", "answer", "completion", "parsed_answer",
                    "correct", "completion_tokens",
                )}, **analyze_traces(row, traces[row["id"]], style)}
                for row in rows
            ]
            for row in analyzed:
                trace_rows.append({**header, **row})
            by_shape = defaultdict(list)
            for row in analyzed:
                by_shape[row["shape"]].append(row)
            for shape, subset in [("all", analyzed), *sorted(by_shape.items())]:
                trace_summaries.append({**header, "shape": shape, **summarize_traces(subset)})
                categorized = Counter(row["category"] for row in subset if not row["correct"])
                failures.extend({**header, "shape": shape, "category": category, "errors": count}
                                for category, count in sorted(categorized.items()))
    for name, rows in (("scored_checkpoints", checkpoints), ("accuracy_by_structure", accuracy),
                       ("visible_trace_predictions", trace_rows), ("trace_component_summary", trace_summaries),
                       ("trace_error_counts", failures), ("paired_trace_outcome_changes", list(paired_changes(trace_rows)))):
        write_csv(args.out_dir / f"{name}.csv", rows)
    plot_sft_curves(checkpoints, args.out_dir / "sft_accuracy_learning_curves.png", args.plot_seed)
    plot_confirmation(args.runs_dir, args.out_dir)
    print(f"Wrote {len(checkpoints)} scored prediction sets and {len(trace_rows)} trace checks.")


if __name__ == "__main__":
    main()
