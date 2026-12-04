"""Figures for the E2 report, drawn from analysis.json."""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

res = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
OPS = [4, 6, 8, 10, 12, 14, 16, 18, 20]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#9a9893", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.spines.top": False, "axes.spines.right": False})
COL = {"seed0.1": "#2a78d6", "seed1": "#eb6834", "seed10": "#1baf7a"}
NAME = {"seed0.1": "0.1% seed", "seed1": "1% seed", "seed10": "10% seed"}


def frame(ax, title):
    ax.axvspan(11, 15, color="#f2f1ee", zorder=0)
    ax.axvspan(15, 21, color="#e9e8e4", zorder=0)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color="#0b0b0b")
    ax.set_xticks(OPS)
    ax.set_xlim(3, 21)
    ax.set_ylim(-3, 100)
    ax.set_xlabel("number of operations (op)")
    ax.grid(axis="y", color="#e3e2de", lw=0.6)
    ax.text(13, 95, "op 12-14", ha="center", fontsize=8, color="#7a7873")
    ax.text(18, 95, "op 16-20", ha="center", fontsize=8, color="#7a7873")


# Figure 1: strict pass@1 / pass@64 per op, all six checkpoints
P = res["per_op"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, (k, title) in zip(axes, [(0, "Strict pass@1"), (1, "Strict pass@64")]):
    frame(ax, title)
    for s in ["seed0.1", "seed1", "seed10"]:
        ax.plot(OPS, [P[s + "_base"][str(o)][k] for o in OPS], ls="--", lw=1.5, color=COL[s], marker="o", ms=3.5, alpha=0.75)
        ax.plot(OPS, [P[s + "_rl"][str(o)][k] for o in OPS], ls="-", lw=2, color=COL[s], marker="o", ms=4.5, label=f"{NAME[s]}, RL")
axes[0].set_ylabel("% of problems (context B)")
h, l = axes[1].get_legend_handles_labels()
h.append(Line2D([0], [0], color="#7a7873", ls="--", lw=1.5))
l.append("base (dashed, same colour)")
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(f"{OUT}/e2_perop.png", dpi=300)
plt.close(fig)

# Figure 2: forward vs solve-for-x, 1% RL vs 10% RL, strict pass@1
M = res["per_op_mode"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, (t, title) in zip(axes, [("forward", "Forward problems"), ("solve-x", "Solve-for-x problems")]):
    frame(ax, title)
    for s in ["seed1", "seed10"]:
        ax.plot(OPS, [M[s + "_rl"][str(o)][t][0] for o in OPS], lw=2, color=COL[s], marker="o", ms=4.5, label=f"{NAME[s]}, RL")
axes[0].set_ylabel("strict pass@1 (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(f"{OUT}/e2_by_type.png", dpi=300)
