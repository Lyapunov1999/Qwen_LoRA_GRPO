"""Plot sampling diagnostics saved by explore.py without loading the model."""

import argparse
import csv
from pathlib import Path

from data import DIFFICULTIES
from plot import read_json


def load_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def draw_curves(axis, rows, x_key, y_key, colors, divisor=1.0):
    for temperature, color in colors.items():
        points = sorted(
            (int(row[x_key]), float(row[y_key]) / divisor)
            for row in rows
            if float(row["temperature"]) == temperature and row[y_key]
        )
        if points:
            xs, ys = zip(*points)
            axis.plot(xs, ys, color=color, marker="o", markersize=4, linewidth=1.8)


def plot_experiment(experiment, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    metadata = read_json(experiment / "metadata.json", {})
    summaries = load_rows(experiment / "summary.csv")
    profiles = load_rows(experiment / "performance.csv")
    if not summaries or not profiles:
        raise ValueError(f"No scored rollouts or performance profiles in {experiment}.")
    temperatures = sorted({float(row["temperature"]) for row in summaries})
    palette = plt.get_cmap("viridis")
    colors = {temperature: palette(0.12 + 0.73 * i / max(len(temperatures) - 1, 1))
              for i, temperature in enumerate(temperatures)}
    group_sizes = sorted({int(row["group_size"]) for row in summaries})
    sampled_sizes = sorted({int(row["sampled_group_size"]) for row in profiles})
    figure = plt.figure(figsize=(13.5, 12.5), layout="constrained", facecolor="white")
    grid = figure.add_gridspec(5, 3, height_ratios=(0.46, 1, 1, 1, 1))
    header = figure.add_subplot(grid[0, :])
    header.set_axis_off()
    axes = [[figure.add_subplot(grid[row, column]) for column in range(3)] for row in range(1, 5)]

    n = metadata.get("per_difficulty")
    settings = [f"{n} training prompts per difficulty"] if n is not None else []
    if "top_p" in metadata:
        settings.append(f"top-p {metadata['top_p']:g}")
    source = metadata.get("adapter")
    policy = f"{Path(source).parent.name}/{Path(source).name}" if source else "Frozen base"
    header.text(0.5, 0.98, f"{policy} sampling diagnostics", transform=header.transAxes,
                ha="center", va="top", fontsize=16, fontweight="bold")
    header.text(0.5, 0.56, " · ".join(settings), transform=header.transAxes,
                ha="center", va="center", fontsize=10, color="#465161")
    header.legend(handles=[Line2D([0], [0], marker="o", color=color, label=f"T = {temperature:g}")
                           for temperature, color in colors.items()],
                  ncols=min(len(colors), 5), frameon=False, loc="lower center", borderaxespad=0)

    metrics = (
        ("pass_at_k", "At least one correct sample"),
        ("baseline_informative_group_rate", "Three-level reward: informative groups"),
        ("binary_informative_group_rate", "Binary reward: informative groups"),
    )
    for column, difficulty in enumerate(DIFFICULTIES):
        rows = [row for row in summaries if row["difficulty"] == difficulty]
        for index, (field, title) in enumerate(metrics):
            axis = axes[index][column]
            draw_curves(axis, rows, "group_size", field, colors)
            if index == 0:
                axis.set_title(difficulty.title(), fontweight="semibold")
            axis.set(ylim=(0, 1.03), xticks=group_sizes)
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            if column == 0:
                axis.set_ylabel(title)
            if index == 2:
                axis.set_xlabel("Group size (k)")

    format_axis, speed_axis, memory_axis = axes[3]
    draw_curves(format_axis, [row for row in summaries if row["difficulty"] == "overall"],
                "group_size", "format_compliance_rate", colors)
    format_axis.set(title="Format compliance (overall)", xlabel="Group size (k)", ylim=(0, 1.03), xticks=group_sizes)
    format_axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    draw_curves(speed_axis, profiles, "sampled_group_size", "completions_per_second", colors)
    draw_curves(memory_axis, profiles, "sampled_group_size", "peak_cuda_allocated_bytes", colors, divisor=2**30)
    profile_label = "Sampled group size"
    if metadata.get("paired_prefixes") and set(sampled_sizes) != set(group_sizes):
        profile_label += "\nNo measurements for smaller prefixes"
    speed_label = profile_label
    first_profile = profiles[0]
    if first_profile["peak_cuda_allocated_bytes"]:
        first_temperature = float(first_profile["temperature"])
        first_group_size = first_profile["sampled_group_size"]
        speed_label += f"\nFirst measurement (T={first_temperature:g}, G={first_group_size}) includes CUDA startup"
    speed_axis.set(title="Sampling throughput", xlabel=speed_label, ylabel="Completions / second", xticks=sampled_sizes)
    memory_axis.set(title="Peak GPU memory", xlabel=profile_label, ylabel="Allocated GiB", xticks=sampled_sizes)
    if not memory_axis.lines:
        memory_axis.text(0.5, 0.5, "No CUDA memory measurement", ha="center", transform=memory_axis.transAxes)
        memory_axis.set_yticks([])

    for row in axes:
        for axis in row:
            axis.spines[["right", "top"]].set_visible(False)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#E4E8EE")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=165)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, action="extend", nargs="+", required=True)
    parser.add_argument("--output", type=Path, help="Override exploration.png for a single experiment.")
    args = parser.parse_args()
    if args.output is not None and len(args.experiment) != 1:
        parser.error("--output is only available for a single experiment.")
    for experiment in args.experiment:
        output = args.output or experiment / "exploration.png"
        plot_experiment(experiment, output)
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
