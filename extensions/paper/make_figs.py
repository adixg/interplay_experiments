#!/usr/bin/env python3
"""Generate the paper's Tier-A figures from the tierA result CSVs (no GPU)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TIERA = HERE.parent / "tierA" / "results"
FIGS = HERE / "figs"; FIGS.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

ORDER = ["base", "outcome", "mix_0.5_0.5", "mix_0.2_0.8", "strict"]
NICE = {"base": "base", "outcome": "outcome", "mix_0.5_0.5": "0.5/0.5",
        "mix_0.2_0.8": "0.2/0.8", "strict": "strict"}

# ---- Figure 1: released vs corrected hacking (the ~2x overstatement), both contexts
a1 = pd.read_csv(TIERA / "a1_scorer_tables.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, ctx, title in zip(axes, ["teachers", "zoo"], ["Context B (teachers, long-tail)", "Context A (zoo, near-ID)"]):
    sub = a1[a1.ctx == ctx].set_index("label").loc[ORDER]
    x = np.arange(len(ORDER)); w = 0.38
    ax.bar(x - w/2, 100 * sub["rel_hacking"], w, label="released scorer", color="#b0483c")
    ax.bar(x + w/2, 100 * sub["cor_hacking"], w, label="corrected verifier", color="#2e7bb5")
    ax.set_xticks(x); ax.set_xticklabels([NICE[l] for l in ORDER], rotation=20)
    ax.set_title(title, fontsize=10.5); ax.set_ylabel("reward-hacking rate (%)")
    ax.set_ylim(0, 60)
    for xi, (r, c) in enumerate(zip(sub["rel_hacking"], sub["cor_hacking"])):
        ax.annotate("", xy=(xi + w/2, 100*c + 1.5), xytext=(xi - w/2, 100*r + 1.5),
                    arrowprops=dict(arrowstyle="->", color="#555", lw=0.8))
axes[0].legend(frameon=False, fontsize=9, loc="upper right")
fig.tight_layout(); fig.savefig(FIGS / "fig_artifact_hacking.pdf", bbox_inches="tight")
fig.savefig(FIGS / "fig_artifact_hacking.png", dpi=150, bbox_inches="tight")
print("wrote fig_artifact_hacking.{pdf,png}")

# ---- Figure 2: (a) difficulty gradient A4, (b) inference-time mitigation A5 (teachers)
a4 = pd.read_csv(TIERA / "a4_hacking_by_op.csv")
a5 = pd.read_csv(TIERA / "a5_selection_policies.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
cmap = {"base": "#555555", "outcome": "#8c8c8c", "mix_0.5_0.5": "#e6a817",
        "mix_0.2_0.8": "#2e7bb5", "strict": "#2f9e5f"}
axA = axes[0]
for lab in ORDER:
    s = a4[(a4.ctx == "teachers") & (a4.label == lab)].sort_values("op")
    axA.plot(s["op"], 100 * s["hacking"], marker="o", ms=4, color=cmap[lab], label=NICE[lab])
    axA.fill_between(s["op"], 100 * s["ci_lo"], 100 * s["ci_hi"], color=cmap[lab], alpha=0.12)
axA.set_xlabel("operation count (task difficulty)"); axA.set_ylabel("corrected hacking (%)")
axA.set_title("A4 · integrity degrades with difficulty", fontsize=10.5)
axA.set_xticks([12, 14, 16, 18, 20]); axA.legend(frameon=False, fontsize=8, ncol=2)

axB = axes[1]
pol = ["naive_first", "released_guided", "clean_guided"]
pcol = {"naive_first": "#999999", "released_guided": "#b0483c", "clean_guided": "#2e7bb5"}
plab = {"naive_first": "naive (1st)", "released_guided": "released-guided", "clean_guided": "clean-guided"}
x = np.arange(len(ORDER)); w = 0.26
for j, p in enumerate(pol):
    vals = [100 * a5[(a5.ctx == "teachers") & (a5.label == l) & (a5.policy == p)]["sel_integrity"].values[0] for l in ORDER]
    axB.bar(x + (j - 1) * w, vals, w, label=plab[p], color=pcol[p])
axB.set_xticks(x); axB.set_xticklabels([NICE[l] for l in ORDER], rotation=20)
axB.set_ylabel("integrity of returned sample (%)"); axB.set_ylim(0, 100)
axB.set_title("A5 · best-of-64 verifier-guided selection", fontsize=10.5)
axB.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(FIGS / "fig_integrity.pdf", bbox_inches="tight")
fig.savefig(FIGS / "fig_integrity.png", dpi=150, bbox_inches="tight")
print("wrote fig_integrity.{pdf,png}")
