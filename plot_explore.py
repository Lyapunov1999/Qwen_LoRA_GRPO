"""Plot sampling diagnostics saved by explore.py without loading the model."""

import argparse
import csv
from pathlib import Path

from data import DIFFICULTIES
from plot import read_json


def load_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sampling_pair(row, metadata):
    top_p = row.get("top_p") or metadata.get("top_p")
    return float(row["temperature"]), float(top_p) if top_p is not None else None


def draw_curves(axis, rows, x_key, y_key, colors, metadata, *, divisor=1.0, linestyle="-"):
    for pair, color in colors.items():
        points = sorted(
            (int(row[x_key]), float(row[y_key]) / divisor)
            for row in rows
            if sampling_pair(row, metadata) == pair and row.get(y_key) not in (None, "")
        )
        if points:
            xs, ys = zip(*points)
            marker = "o" if linestyle == "-" else None
            axis.plot(xs, ys, color=color, marker=marker, markersize=4, linewidth=1.8, linestyle=linestyle)


def plot_process_rewards(summaries, metadata, output):
    """Plot research rewards on separate axes without changing legacy probe figures."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    pairs = sorted({sampling_pair(row, metadata) for row in summaries})
    styles = {pair: ["-", "--", ":", "-."][index % 4] for index, pair in enumerate(pairs)}
    group_sizes = sorted({int(row["group_size"]) for row in summaries})
    rewards = {"binary": ("Outcome", "#164E82"), "process": ("Process", "#B34712"),
               "combined": ("Combined", "#11816F")}
    figure, axes = plt.subplots(3, len(DIFFICULTIES), figsize=(13, 9), constrained_layout=True)
    figure.suptitle("Verified reward signal · training-only research probe", fontweight="semibold")
    end = max(
        float(row[f"{reward}_mean_within_group_reward_variance"])
        for row in summaries for reward in rewards
    )
    wrong_groups = max(int(row["all_incorrect_with_process_signal_groups"]) for row in summaries)
    for column, difficulty in enumerate(DIFFICULTIES):
        rows = [row for row in summaries if row["difficulty"] == difficulty]
        axes[0, column].set_title(difficulty.title(), fontweight="semibold")
        for pair, line in styles.items():
            for reward, (_, color) in rewards.items():
                draw_curves(axes[0, column], rows, "group_size", f"{reward}_informative_group_rate",
                            {pair: color}, metadata, linestyle=line)
                draw_curves(axes[1, column], rows, "group_size", f"{reward}_mean_within_group_reward_variance",
                            {pair: color}, metadata, linestyle=line)
            draw_curves(axes[2, column], rows, "group_size", "all_incorrect_with_process_signal_groups",
                        {pair: rewards["process"][1]}, metadata, linestyle=line)
        axes[0, column].set_ylim(0, 1.05)
        axes[0, column].yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axes[1, column].set_ylim(0, (end or 0.01) * 1.08)
        axes[2, column].set(xlabel="Group size (k)", ylim=(0, wrong_groups * 1.10 + 1))
        axes[2, column].yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=2))
        for row in range(3):
            axis = axes[row, column]
            axis.set_xticks(group_sizes)
            axis.spines[["right", "top"]].set_visible(False)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#E4E8EE")
    for axis, ylabel in zip(axes[:, 0], ("Informative groups", "Mean within-group variance",
                                       "All wrong with process signal\n(group count)"), strict=True):
        axis.set_ylabel(ylabel)
    handles = [Line2D([0], [0], color=color, label=label) for label, color in rewards.values()]
    handles.extend(
        Line2D([0], [0], color="#6B7280", linestyle=line, label=f"T={temp:g}, p={top_p:g}")
        for (temp, top_p), line in styles.items()
    )
    figure.legend(handles=handles, ncols=min(len(handles), 6), frameon=False, loc="outside lower center")
    figure.savefig(output, dpi=165)
    plt.close(figure)


def plot_experiment(experiment, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    metadata = read_json(experiment / "metadata.json", {})
    summaries = load_rows(experiment / "summary.csv")
    profiles = [row for row in load_rows(experiment / "performance.csv") if row.get("difficulty", "overall") == "overall"]
    if not summaries or not profiles:
        raise ValueError(f"No scored rollouts or performance profiles in {experiment}.")
    pairs = sorted({sampling_pair(row, metadata) for row in summaries})
    palette = plt.get_cmap("viridis")
    colors = {pair: palette(0.12 + 0.73 * i / max(len(pairs) - 1, 1)) for i, pair in enumerate(pairs)}
    group_sizes = sorted({int(row["group_size"]) for row in summaries})
    sampled_sizes = sorted({int(row["sampled_group_size"]) for row in profiles})
    figure = plt.figure(figsize=(13.5, 14), layout="constrained", facecolor="white")
    grid = figure.add_gridspec(6, 3, height_ratios=(0.46, 1, 1, 1, 1, 1))
    header = figure.add_subplot(grid[0, :])
    header.set_axis_off()
    axes = [[figure.add_subplot(grid[row, column]) for column in range(3)] for row in range(1, 6)]

    n = metadata.get("per_difficulty")
    settings = [f"{n} {metadata.get('split', 'training')} prompts per difficulty"] if n is not None else []
    if "max_new_tokens" in metadata:
        settings.append(f"{metadata['max_new_tokens']} sampled-token cap")
    source = metadata.get("adapter")
    policy = f"{Path(source).parent.name}/{Path(source).name}" if source else "Frozen base"
    header.text(0.5, 0.98, f"{policy} sampling diagnostics", transform=header.transAxes,
                ha="center", va="top", fontsize=16, fontweight="bold")
    header.text(0.5, 0.56, " · ".join(settings), transform=header.transAxes,
                ha="center", va="center", fontsize=10, color="#465161")
    labels = [Line2D([0], [0], marker="o", color=color,
                     label=f"T={temperature:g}, p={top_p:g}" if top_p is not None else f"T={temperature:g}")
              for (temperature, top_p), color in colors.items()]
    if "greedy_accuracy_by_difficulty" in metadata:
        labels.append(Line2D([0], [0], color="#6B7280", linestyle="--", label="Greedy accuracy"))
    header.legend(handles=labels,
                  ncols=min(len(labels), 5), frameon=False, loc="lower center", borderaxespad=0)

    variance_field = "binary_mean_within_group_reward_variance"
    max_variance = max(
        (float(row[variance_field]) for row in summaries
         if row["difficulty"] != "overall" and row.get(variance_field) not in (None, "")),
        default=0.0,
    )
    metrics = (
        ("pass_at_k", "Pass@k"),
        ("baseline_informative_group_rate", "Informative groups\nThree-level reward"),
        ("binary_informative_group_rate", "Informative groups\nBinary reward"),
        (variance_field, "Within-group variance\nBinary reward"),
    )
    for column, difficulty in enumerate(DIFFICULTIES):
        rows = [row for row in summaries if row["difficulty"] == difficulty]
        for index, (field, title) in enumerate(metrics):
            axis = axes[index][column]
            curve_rows = rows
            if index == 0:
                # The mean of the largest sampled group estimates single-draw accuracy more precisely.
                pass_at_one = [
                    {**row, field: row["pass_at_1"], "group_size": 1}
                    for row in rows if int(row["group_size"]) == max(group_sizes)
                ]
                curve_rows = [*rows, *pass_at_one]
                greedy_accuracy = metadata.get("greedy_accuracy_by_difficulty", {}).get(difficulty)
                if greedy_accuracy is not None:
                    axis.axhline(greedy_accuracy, color="#6B7280", linestyle="--", linewidth=1)
            draw_curves(axis, curve_rows, "group_size", field, colors, metadata)
            if index == 0:
                axis.set_title(difficulty.title(), fontweight="semibold")
            axis.set_xticks([1, *group_sizes] if index == 0 else group_sizes)
            if index < 3:
                axis.set_ylim(0, 1.03)
                axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            elif not axis.lines:
                axis.text(0.5, 0.5, "No variance measurement", ha="center", transform=axis.transAxes)
                axis.set_yticks([])
            else:
                axis.set_ylim(0, max_variance * 1.1 or 0.1)
            if column == 0:
                axis.set_ylabel(title)
            if index == 2:
                draw_curves(axis, rows, "group_size", "iid_pooled_informative_estimate", colors, metadata, linestyle=":")
                draw_curves(axis, rows, "group_size", "iid_prompt_informative_estimate", colors, metadata, linestyle="--")
                if column == 0 and "iid_pooled_informative_estimate" in rows[0]:
                    axis.legend(handles=[
                        Line2D([0], [0], color="#6B7280", label="Observed", marker="o"),
                        Line2D([0], [0], color="#6B7280", label="IID, pooled p", linestyle=":"),
                        Line2D([0], [0], color="#6B7280", label="IID, per-prompt p", linestyle="--"),
                    ], fontsize=8, loc="best")
            if index == 3:
                axis.set_xlabel("Group size (k)")

    format_axis, speed_axis, memory_axis = axes[4]
    draw_curves(format_axis, [row for row in summaries if row["difficulty"] == "overall"],
                "group_size", "format_compliance_rate", colors, metadata)
    format_axis.set(title="Format compliance (overall)", xlabel="Group size (k)", ylim=(0, 1.03), xticks=group_sizes)
    format_axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    draw_curves(speed_axis, profiles, "sampled_group_size", "completions_per_second", colors, metadata)
    draw_curves(memory_axis, profiles, "sampled_group_size", "peak_cuda_allocated_bytes", colors, metadata, divisor=2**30)
    profile_label = "Sampled group size"
    if metadata.get("paired_prefixes") and set(sampled_sizes) != set(group_sizes):
        profile_label += "\nNo measurements for smaller prefixes"
    speed_label = profile_label
    first_profile = profiles[0]
    if first_profile["peak_cuda_allocated_bytes"] and "greedy_seconds" not in metadata:
        first_temperature = float(first_profile["temperature"])
        first_group_size = first_profile["sampled_group_size"]
        speed_label += f"\nFirst measurement (T={first_temperature:g}, G={first_group_size}) includes CUDA startup"
    speed_axis.set(title="Sampling throughput", xlabel=speed_label, ylabel="Completions / second", xticks=sampled_sizes)
    memory_axis.set(title="Peak GPU memory", xlabel=profile_label, ylabel="Allocated GiB", xticks=sampled_sizes)
    speed_axis.set_ylim(bottom=0)
    if not memory_axis.lines:
        memory_axis.text(0.5, 0.5, "No CUDA memory measurement", ha="center", transform=memory_axis.transAxes)
        memory_axis.set_yticks([])
    else:
        memory_axis.set_ylim(bottom=0)

    for row in axes:
        for axis in row:
            axis.spines[["right", "top"]].set_visible(False)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#E4E8EE")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=165)
    plt.close(figure)
    if "process_informative_group_rate" in summaries[0]:
        filename = "process_rewards.png" if output.name == "exploration.png" else f"{output.stem}_process_rewards.png"
        plot_process_rewards(summaries, metadata, output.with_name(filename))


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
