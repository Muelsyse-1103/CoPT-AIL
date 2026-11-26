"""Plot the training-set evaluation, retaining each paired training seed."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np


def plot(directory):
    with (directory / "learning_curves.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    modes = ("deterministic", "stochastic")
    arms = {
        "zero": ("Zero terminal continuation", "#375b8c", "-", "o"),
        "absorbing": ("Negative absorbing value", "#b35625", "--", "s"),
    }
    metrics = {
        "return_mean": "True return",
        "forward_mean": "Forward reward",
        "full": "Healthy 1,000-step episodes",
    }
    steps = np.array(sorted({int(row["step"]) for row in rows}))
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.1), sharex=True)
    for col, (metric, title) in enumerate(metrics.items()):
        for row_idx, mode in enumerate(modes):
            ax = axes[row_idx, col]
            ax.grid(axis="y", color="#e7ebef", linewidth=.8)
            ax.set_axisbelow(True)
            for arm, (label, color, style, marker) in arms.items():
                values = []
                for seed in (0, 1, 2):
                    group = sorted((r for r in rows if r["arm"] == arm and r["mode"] == mode
                                    and int(r["seed"]) == seed), key=lambda r: int(r["step"]))
                    assert [int(x["step"]) for x in group] == steps.tolist()
                    y = [float(x[metric]) / (int(x["count"]) if metric == "full" else 1) for x in group]
                    values.append(y)
                    ax.plot(steps, y, color=color, ls=style, alpha=.26, lw=1)
                ax.plot(steps, np.mean(values, axis=0), color=color, ls=style, marker=marker,
                        lw=2, ms=4.5, label=label)
            if row_idx == 0:
                ax.set_title(title, loc="left", fontweight="semibold")
            else:
                ax.set_xlabel("Online environment steps")
            if col == 0:
                ax.set_ylabel(mode.capitalize())
            if metric == "full":
                ax.set_ylim(-.03, 1.03)
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_xticks(steps)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:g}k" if v else "0"))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.074, .905), ncol=2, frameon=False)
    fig.suptitle("Hopper-v5 · Effect of terminal Bellman continuation",
                 x=.08, y=.975, ha="left", fontweight="bold", fontsize=16)
    fig.text(.08, .92, "Episode 987 · Fixed BC4000 reward, actor initialization and KL reference",
             color="#485260")
    fig.text(.08, .024, "Thick lines show three paired-seed means. Thin lines show individual seeds. "
             "Each point uses eight evaluation episodes per seed and mode.", color="#485260", fontsize=9)
    fig.subplots_adjust(left=.08, right=.98, bottom=.12, top=.78, wspace=.28, hspace=.25)
    fig.savefig(directory / "learning_curves.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
