"""Plot saved training and greedy validation results without rerunning a model."""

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
    from matplotlib.ticker import PercentFormatter

    colors = plt.get_cmap("tab10").colors
    rewards = []
    zero_reward_std = []
    rollout_rates = []
    sft_losses = []
    checkpoints = []
    for index, experiment in enumerate(args.experiment):
        label = experiment.resolve().name
        color = colors[index % len(colors)]
        grpo_history = read_json(experiment / "grpo" / "history.json", [])
        if grpo_history:
            rewards.append((label, grpo_history, "reward", color, "-"))
            zero_reward_std.append((label, grpo_history, "frac_reward_zero_std", color, "-"))
            rollout_rates.extend([
                (f"{label}: correct", grpo_history, "rewards/correct_answer_rate/mean", color, "-"),
                (f"{label}: formatted", grpo_history, "rewards/format_compliance_rate/mean", color, "--"),
            ])
        sft_history = read_json(experiment / "sft" / "history.json", [])
        if sft_history:
            sft_losses.append((label, sft_history, "loss", color, "-"))
        validation = read_json(experiment / "validation" / "metrics.json", {})
        if not validation:
            validation = read_json(experiment / "metrics.json", {})
        intermediate = read_json(experiment / "validation_sft" / "metrics.json", {})
        if "accuracy" in intermediate:
            checkpoints.append((f"{label}: SFT", intermediate, color, "//"))
        if "accuracy" in validation:
            checkpoints.append((label, validation, color, None))

    panels = [
        ("Mean GRPO reward", "GRPO optimizer step", "Reward", rewards, False),
        ("Zero reward dispersion", "GRPO optimizer step\nBatch scaling uses batch-wide dispersion.",
         "Zero standard deviation", zero_reward_std, True),
        ("Sampled GRPO completions", "GRPO optimizer step", "Fraction of completions", rollout_rates, True),
        ("SFT training loss", "SFT optimizer step", "Completion cross-entropy", sft_losses, False),
    ]
    panels = [panel for panel in panels if panel[3]]
    count = len(panels) + bool(checkpoints)
    if not count:
        parser.error("No training histories or validation metrics found in these directories.")

    columns = min(count, 2)
    rows = (count + columns - 1) // columns
    figure = plt.figure(figsize=(7 * columns, 3.7 * rows), layout="constrained", facecolor="white")
    grid = figure.add_gridspec(rows, columns)
    for index, (title, xlabel, ylabel, curves, percent) in enumerate(panels):
        axis = figure.add_subplot(grid[index // columns, index % columns])
        plot_curves(axis, curves)
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
        if percent:
            axis.set_ylim(0, 1.03)
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    if checkpoints:
        index = len(panels)
        start = index % columns
        axis = figure.add_subplot(grid[index // columns, start:])
        plot_validation(axis, checkpoints)
        axis.set(title="Greedy validation accuracy", ylabel="Exact match", ylim=(0, 1.03))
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
