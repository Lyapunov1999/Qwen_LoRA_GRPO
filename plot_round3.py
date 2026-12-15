"""Render round-three model comparisons from saved metrics and checkpoint history."""

import argparse
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import yaml

from data import SPLIT_SIZES
from plot import plot_validation, read_json


def save(figure, output):
    for axis in figure.axes:
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def score(rows, split):
    return [row for row in rows if split in row]


def stage_runs(root, stage):
    for history in sorted(root.glob(f"*/{stage}/checkpoint_history.json")):
        run = history.parents[1]
        metadata = read_json(run / "metadata.json", {})
        if metadata.get("status") != "completed" or metadata.get("smoke"):
            continue
        if metadata.get("evaluation_split") != "development":
            continue
        config = yaml.safe_load((run / "resolved_config.yaml").read_text(encoding="utf-8"))
        yield run, config, score(read_json(history, []), "development")


def learning_curves(root, output, stage):
    experiments = list(stage_runs(root, stage))
    if not any(rows for _, _, rows in experiments):
        return
    panels = (
        [("epoch", "SFT epoch", "overall"), ("epoch", "SFT epoch", "medium"),
         ("epoch", "SFT epoch", "hard"), ("step", "Optimizer step", "loss")]
        if stage == "sft" else [
            ("step", "Optimizer step", "overall"), ("step", "Optimizer step", "medium"),
            ("step", "Optimizer step", "hard"), ("prompt_groups", "Fresh prompt groups", "overall"),
            ("generated_completion_tokens", "Generated completion tokens", "overall"),
            ("elapsed_stage_seconds", "Elapsed wall time (s)", "overall"),
        ]
    )
    columns = 2 if stage == "sft" else 3
    fig, axes = plt.subplots(len(panels) // columns, columns, figsize=(5.6 * columns, 4 * (len(panels) // columns)),
                             layout="constrained")
    for axis, (key, xlabel, difficulty) in zip(axes.flat, panels, strict=True):
        if difficulty == "loss":
            for run, _, _ in experiments:
                rows = read_json(run / "sft" / "history.json", [])
                points = [(row["step"], row["loss"]) for row in rows if "loss" in row]
                if points:
                    steps, losses = zip(*points, strict=True)
                    axis.plot(steps, losses, label=run.name)
            axis.set(xlabel=xlabel, ylabel="Completion-token training loss")
            continue
        for run, _, rows in experiments:
            plotted = [row for row in rows if row.get(key) is not None]
            if not plotted:
                continue
            baseline = read_json(run / "development_sft" / "metrics.json", {})
            if baseline:
                plotted = [{key: 0, "development": baseline}, *plotted]
            accuracy = [
                row["development"]["accuracy_by_difficulty"][difficulty] if difficulty != "overall"
                else row["development"]["accuracy"] for row in plotted
            ]
            axis.plot([row[key] for row in plotted], accuracy, marker=".", label=run.name)
        axis.set(xlabel=xlabel, ylabel=f"{difficulty.title()} development accuracy")
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    handles, legend = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, legend, loc="outside lower center", ncol=min(4, len(handles)), fontsize=7, frameon=False)
    save(fig, output / f"{stage}_learning_curves.png")


def rank_lr_comparison(root, output):
    experiments = list(stage_runs(root, "sft"))
    rank, lr = [], []
    for run, config, rows in experiments:
        if not rows:
            continue
        result = (run.name, config, max(row["development"]["accuracy"] for row in rows))
        if re.fullmatch(r"sft_r[0-9]+_dev", run.name):
            rank.append(result)
        elif "_lr" in run.name:
            lr.append(result)
    if not rank:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    rank.sort(key=lambda row: row[1]["lora"]["r"])
    for axis, items, key, xlabel in (
        (axes[0], rank, lambda cfg: cfg["lora"]["r"], "Q/V LoRA rank"),
        (axes[1], lr + [row for row in rank if row[1]["lora"]["r"] in {item[1]["lora"]["r"] for item in lr}],
         lambda cfg: cfg["sft"]["learning_rate"], "SFT learning rate"),
    ):
        if not items:
            axis.set_axis_off()
            continue
        ticks = sorted({key(config) for _, config, _ in items})
        for name, config, accuracy in items:
            axis.scatter(key(config), accuracy, s=55, zorder=3, color="#0969da")
            if axis is axes[0]:
                count = read_json(root / name / "metadata.json", {})["trainable_parameters"]
                axis.annotate(f"{count:,}", (key(config), accuracy), xytext=(0, 8),
                              textcoords="offset points", ha="center", fontsize=8)
        axis.set(xlabel=xlabel, ylabel="Best development accuracy")
        axis.set_xticks(ticks, ticks if axis is axes[0] else [f"{value:.0e}" for value in ticks])
        axis.margins(x=0.12, y=0.25)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, output / "sft_rank_budget_and_lr.png")


def gap_and_difficulty(root, output):
    historical = root.parent
    references = [
        ("Frozen", "base", historical / "base" / "validation"),
        ("R1 SFT", "round1_sft", historical / "sft" / "validation"),
        ("R2 SFT e1", "round2_sft_e1", historical / "improve" / "full_sft_attention" / "validation_epoch_1"),
        ("R2 SFT e3", "round2_sft_e3", historical / "improve" / "full_sft_attention" / "validation_epoch_3"),
        ("R2 SFT e5", "round2_sft_e5", historical / "improve" / "full_sft_attention" / "validation"),
        ("R2 GRPO", "round2_grpo", historical / "improve" / "grpo_full_epoch3" / "validation"),
    ]
    scored = []
    for label, diagnostic, validation in references:
        train = read_json(root / "diagnostics" / f"train_{diagnostic}" / "metrics.json", {})
        valid = read_json(validation / "metrics.json", {})
        if train and valid:
            scored.append((label, train, valid))
    for path in sorted(root.glob("*/training_full/metrics.json")):
        run = path.parents[1]
        valid = read_json(run / "validation" / "metrics.json", {})
        if valid:
            scored.append((run.name, read_json(path, {}), valid))
    for path in sorted(root.glob("formal_grpo_*/grpo/checkpoint_evaluations/step_*/train/metrics.json")):
        run = path.parents[4]
        step_folder = path.parents[1]
        valid = read_json(step_folder / "metrics.json", {})
        train = read_json(path, {})
        if valid and train.get("examples") == SPLIT_SIZES["train"]:
            scored.append((f"{run.name}@{step_folder.name.removeprefix('step_')}", train, valid))
    if not scored:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for axis, category in zip(axes, ("overall", "hard"), strict=True):
        for i, (_, train, valid) in enumerate(scored):
            values = [item["accuracy"] if category == "overall" else item["accuracy_by_difficulty"]["hard"]
                      for item in (train, valid)]
            axis.plot([i, i], values, color="#a2a8b1")
            axis.scatter([i - 0.07, i + 0.07], values, color=["#0969da", "#d34f2a"], zorder=3)
        axis.scatter([], [], color="#0969da", label="Train (n=1,800)")
        axis.scatter([], [], color="#d34f2a", label="Validation (n=300)")
        axis.set(title=f"{category.title()} exact match", xticks=range(len(scored)), xticklabels=[r[0] for r in scored])
        axis.tick_params(axis="x", labelrotation=24)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.legend(frameon=False)
    save(fig, output / "training_validation_gap.png")

    eligible = []
    for run in sorted(root.glob("*/validation/metrics.json")):
        folder = run.parents[1]
        metadata = read_json(folder / "metadata.json", {})
        if metadata.get("status") == "completed" and not metadata.get("smoke") and metadata.get("grpo_completed"):
            label = folder.name.removeprefix("formal_grpo_")
            eligible.append((f"{label}: final", read_json(run, {})))
            grpo = metadata["stages"]["grpo"]
            best = grpo.get("best_checkpoint_metrics")
            if best and grpo.get("best_checkpoint_step") != grpo.get("steps"):
                eligible.append((f"{label}: step {grpo['best_checkpoint_step']}", best))
    if eligible:
        fig, axis = plt.subplots(figsize=(11, 4.8), layout="constrained")
        historical_winner = read_json(references[-1][2] / "metrics.json", {})
        if historical_winner:
            eligible.insert(0, ("R2 GRPO", historical_winner))
        colors = plt.get_cmap("tab10").colors
        plot_validation(axis, [(label, metrics, colors[i % len(colors)], None)
                               for i, (label, metrics) in enumerate(eligible)])
        axis.set(title="Eligible GRPO runs on official validation", ylabel="Exact match", ylim=(0, 1.05))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        save(fig, output / "accuracy_by_difficulty.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/round3"))
    args = parser.parse_args()
    output = args.root / "plots"
    output.mkdir(parents=True, exist_ok=True)
    for stage in ("sft", "grpo"):
        learning_curves(args.root, output, stage)
    rank_lr_comparison(args.root, output)
    gap_and_difficulty(args.root, output)


if __name__ == "__main__":
    main()
