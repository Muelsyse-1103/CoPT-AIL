"""Plot seed-level behavior and common-probe diagnostics for three CSIL controls."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np


COLORS = ("#375b8c", "#b35625")
LABELS = {
    "bc4000": "BC4000 reward", "constant": "Expert-mean constant",
    "original": "Original refinement", "tangent": "Bounded tail gradient",
    "immediate": "Immediate actor update", "critic_first": "1,000 critic-only updates",
}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def panel(ax, rows, arms, xkey, ykey, title, percent=False):
    for color, arm, line, marker in zip(COLORS, arms, ("-", "--"), ("o", "s")):
        runs = []
        for seed in ("0", "1", "2"):
            selected = sorted([r for r in rows if r["arm"] == arm and r["seed"] == seed],
                              key=lambda r: int(r[xkey]))
            x = np.array([int(r[xkey]) for r in selected])
            values = np.array([float(r[ykey]) if r[ykey] else np.nan for r in selected])
            assert len(x) and len(np.unique(x)) == len(x)
            runs.append(values)
            ax.plot(x, values, color=color, ls=line, lw=1, alpha=.25)
        ax.plot(x, np.mean(runs, axis=0), marker=marker, ls=line, lw=2, ms=4,
                color=color, label=LABELS[arm])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:g}k" if v >= 1000 else f"{v:g}"))
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylim(-.025, 1.025)
    ax.grid(axis="y", color="#e7ebef", linewidth=.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12, fontweight="semibold")


def plot(stage, directory):
    if stage == "constant":
        rows = read(directory / "constant_confirmation.csv")
        arms = ("bc4000", "constant")
        title = "Hopper-v5 · Frozen versus constant reward"
        subtitle = "Episode 987 · Same BC4000 policy start and KL anchor · Common reset seeds 76000–76011"
        foot = "Thick lines show means across 3 training seeds. Thin lines show individual seeds. Each point uses 12 episodes per seed and mode."
        specs = [(mode, key, f"{label} {name.lower()}", key == "healthy_full")
                 for mode, label in (("deterministic", "Deterministic"), ("stochastic", "Stochastic"))
                 for key, name in (("return_mean", "True return"), ("forward_mean", "Forward reward"),
                                   ("healthy_full", "Healthy full episodes"))]
        panels = [([r for r in rows if r["mode"] == mode], "step", key, name, frac, "Environment steps")
                  for mode, key, name, frac in specs]
        shape = (2, 3)
    elif stage == "refine":
        rows = read(directory / "refine_training.csv")
        probe = read(directory / "refine_coverage.csv")
        arms = ("original", "tangent")
        title = "Hopper-v5 · Online reward refinement"
        subtitle = "Episode 987 · Fixed critic target, reward scale and BC KL temperature"
        foot = "Thick lines show means across 3 training seeds. Thin lines show seeds. Reward panels score a fixed pool of recorded state–action pairs."
        panels = [([r for r in rows if r["mode"] == "stochastic"], "step", key, name, False, "Environment steps")
                  for key, name in (("return_mean", "Stochastic true return"), ("forward_mean", "Stochastic forward reward"))]
        panels += [([r for r in probe if r["stratum"] == stratum], "step", "p01", f"{label} reward P01", False, "Environment steps")
                   for stratum, label in (("near", "Near-state"), ("far", "Far-state"))]
        shape = (2, 2)
    else:
        rows = read(directory / "warmup_training.csv")
        matched = [r for r in read(directory / "warmup_actor_aligned.csv") if r["comparison"] != "env5000"]
        arms = ("immediate", "critic_first")
        title = "Hopper-v5 · Critic prewarm and policy startup"
        subtitle = "Episode 987 · Frozen BC4000 reward · Frozen actor during the first 1,000 online critic updates"
        foot = "Thick lines show three-seed means. Right panels compare the same actor update counts on 12 independent reset seeds."
        panels = [(data, x, "return_mean", f"{mode.capitalize()} true return", False, xlabel)
                  for mode in ("deterministic", "stochastic")
                  for source, x, xlabel in ((rows, "step", "Environment steps"), (matched, "actor_updates", "Actor updates"))
                  for data in [[r for r in source if r["mode"] == mode]]]
        shape = (2, 2)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(*shape, figsize=(12, 6))
    for ax, (series, xkey, key, name, frac, xlabel) in zip(axes.flat, panels):
        panel(ax, series, arms, xkey, key, name, frac)
        ax.set_xlabel(xlabel)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.069, .908), ncol=2, frameon=False)
    fig.suptitle(title, x=.075, y=.978, ha="left", fontweight="bold", fontsize=16)
    fig.text(.075, .922, subtitle, color="#485260")
    fig.text(.075, .017, foot, color="#485260", fontsize=8.8)
    fig.subplots_adjust(left=.075, right=.975, bottom=.12, top=.78, wspace=.24, hspace=.48)
    fig.savefig(directory / f"{stage}_curves.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("constant", "refine", "warmup"))
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    plot(args.stage, args.directory)
