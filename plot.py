"""Plot saved training and greedy development or validation results without rerunning a model."""

import argparse
import json
from math import isfinite
from pathlib import Path

from data import DIFFICULTIES, SPLIT_SIZES


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def plot_curves(axis, curves):
    for label, history, metric, color, linestyle in curves:
        points = [
            (row["step"], row[metric])
            for row in history
            if "step" in row and isinstance(row.get(metric), (int, float)) and isfinite(row[metric])
        ]
        if points:
            steps, values = zip(*points)
            axis.plot(steps, values, marker="." if len(points) < 30 else None,
                      color=color, linestyle=linestyle, label=label)
    if axis.lines:
        axis.legend(fontsize=8, frameon=False)
    else:
        axis.text(0.5, 0.5, "Not logged in these runs", ha="center", transform=axis.transAxes)


def plot_validation(axis, checkpoints):
    width = 0.84 / len(checkpoints)
    categories = ("Overall", *(name.title() for name in DIFFICULTIES))
    for index, (label, metrics, color, hatch) in enumerate(checkpoints):
        accuracy_by_difficulty = metrics.get("accuracy_by_difficulty", {})
        scores = [metrics["accuracy"], *(accuracy_by_difficulty.get(name) for name in DIFFICULTIES)]
        offset = (index - (len(checkpoints) - 1) / 2) * width
        positions = [position + offset for position, score in enumerate(scores) if score is not None]
        values = [score for score in scores if score is not None]
        count = metrics.get("examples")
        if count is not None and count != SPLIT_SIZES["validation"]:
            label = f"{label} (n={count})"
        axis.bar(positions, values, width=width * 0.94, label=label, color=color,
                 hatch=hatch, edgecolor="#253044" if hatch else None, linewidth=0.5)
    axis.set_xticks(range(len(categories)), categories)
    axis.legend(fontsize=8, frameon=False)


def sft_epoch_history(experiment, split):
    history = []
    for directory in experiment.glob(f"{split}_epoch_*"):
        epoch = directory.name.rsplit("_", 1)[-1]
        metrics = read_json(directory / "metrics.json", {})
        if epoch.isdecimal() and "accuracy" in metrics:
            history.append({"step": int(epoch), "overall": metrics["accuracy"],
                            **metrics.get("accuracy_by_difficulty", {})})
    metadata = read_json(experiment / "metadata.json", {})
    if history and metadata.get("mode") == "sft":
        last_epoch = metadata.get("stages", {}).get("sft", {}).get("epoch")
        final = read_json(experiment / split / "metrics.json", {})
        if isinstance(last_epoch, (int, float)) and "accuracy" in final and all(
            row["step"] != last_epoch for row in history
        ):
            history.append({"step": last_epoch, "overall": final["accuracy"],
                            **final.get("accuracy_by_difficulty", {})})
    return sorted(history, key=lambda row: row["step"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, action="extend", nargs="+", required=True)
    parser.add_argument("--output", type=Path, help="Defaults to plots.png in the first experiment directory.")
    args = parser.parse_args()
    for experiment in args.experiment:
        if not experiment.is_dir():
            parser.error(f"Experiment directory does not exist: {experiment}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    colors = plt.get_cmap("tab10").colors
    rewards = []
    informative_groups = []
    zero_reward_std = []
    reward_dispersion = []
    rollout_rates = []
    sft_losses = []
    splits = ("development", "validation")
    checkpoints = {split: [] for split in splits}
    epoch_curves = {split: [] for split in splits}
    exact_informative_metric = "rewards/informative_group_rate/mean"
    for index, experiment in enumerate(args.experiment):
        label = experiment.resolve().name
        color = colors[index % len(colors)]
        grpo_history = read_json(experiment / "grpo" / "history.json", [])
        if grpo_history:
            rewards.append((label, grpo_history, "reward", color, "-"))
            reward_dispersion.append((label, grpo_history, "reward_std", color, "-"))
            if any(exact_informative_metric in row for row in grpo_history):
                informative_groups.append((label, grpo_history, exact_informative_metric, color, "-"))
            else:
                zero_reward_std.append((label, grpo_history, "frac_reward_zero_std", color, "-"))
            rollout_rates.extend([
                (f"{label}: correct", grpo_history, "rewards/correct_answer_rate/mean", color, "-"),
                (f"{label}: formatted", grpo_history, "rewards/format_compliance_rate/mean", color, "--"),
            ])
        sft_history = read_json(experiment / "sft" / "history.json", [])
        if sft_history:
            sft_losses.append((label, sft_history, "loss", color, "-"))
        standalone_metrics = read_json(experiment / "metrics.json", {})
        standalone_split = "development" if label.startswith("development") else "validation"
        for split in splits:
            metrics = read_json(experiment / split / "metrics.json", {})
            if not metrics and split == standalone_split:
                metrics = standalone_metrics
            intermediate = read_json(experiment / f"{split}_sft" / "metrics.json", {})
            if "accuracy" in intermediate:
                checkpoints[split].append((f"{label}: SFT", intermediate, color, "//"))
            if "accuracy" in metrics:
                checkpoints[split].append((label, metrics, color, None))
            epoch_history = sft_epoch_history(experiment, split)
            if epoch_history:
                styles = ("-", "--", ":", "-.")
                for metric, style in zip(("overall", *DIFFICULTIES), styles, strict=True):
                    epoch_curves[split].append((f"{label}: {metric}", epoch_history, metric, color, style))

    panels = [
        ("Mean GRPO reward", "GRPO optimizer step", "Run-specific reward", rewards, False),
        ("GRPO reward dispersion", "GRPO optimizer step", "Native reward standard deviation", reward_dispersion, False),
        ("Informative GRPO groups", "GRPO optimizer step", "Groups with distinct rewards", informative_groups, True),
        ("Zero reward dispersion", "GRPO optimizer step\nBatch scaling uses batch-wide dispersion.",
         "Zero standard deviation", zero_reward_std, True),
        ("Sampled GRPO completions", "GRPO optimizer step", "Fraction of completions", rollout_rates, True),
        ("SFT training loss", "SFT optimizer step", "Completion cross-entropy", sft_losses, False),
    ]
    panels.extend((f"Greedy {split} accuracy by SFT epoch", "SFT epoch", "Exact match", epoch_curves[split], True)
                  for split in splits)
    panels = [panel for panel in panels if panel[3]]
    scored_splits = [split for split in splits if checkpoints[split]]
    count = len(panels) + len(scored_splits)
    if not count:
        parser.error("No training histories or evaluation metrics found in these directories.")

    columns = min(count, 2)
    rows = (count + columns - 1) // columns
    figure = plt.figure(figsize=(7 * columns, 3.7 * rows), layout="constrained", facecolor="white")
    grid = figure.add_gridspec(rows, columns)
    for index, (title, xlabel, ylabel, curves, percent) in enumerate(panels):
        axis = figure.add_subplot(grid[index // columns, index % columns])
        plot_curves(axis, curves)
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
        if xlabel == "SFT epoch":
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        if percent:
            axis.set_ylim(0, 1.03)
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for index, split in enumerate(scored_splits, start=len(panels)):
        column = index % columns
        location = slice(column, columns) if index == count - 1 else column
        axis = figure.add_subplot(grid[index // columns, location])
        plot_validation(axis, checkpoints[split])
        axis.set(title=f"Greedy {split} accuracy", ylabel="Exact match", ylim=(0, 1.03))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))

    for axis in figure.axes:
        axis.spines[["right", "top"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#E4E8EE")
    output = args.output or args.experiment[0] / "plots.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
