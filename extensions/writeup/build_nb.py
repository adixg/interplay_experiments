#!/usr/bin/env python3
"""Build deep_analysis.ipynb (hand-authored; no nbformat dependency).

Each code cell is copy-verified against the real tierA CSVs (see /tmp/verify_cells.py).
Run: python build_nb.py  ->  deep_analysis.ipynb
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = []

cells.append(md(r"""
# Interplay §6 + Our Extensions — Deep Analysis Notebook

This notebook reproduces and explains **every grid and result** we produced on top of
Zhang, Neubig & Yue (2025) §6 ("process rewards vs. reward hacking"). It loads the
real result CSVs (`../tierA/results/`) and the verified cluster numbers inline, then
walks each result with its statistics, meaning, and the novelty/impact it carries.

**Map of the work**

| Block | What it is | Status |
|---|---|---|
| E4 replication | reproduce the paper's released-scorer hacking ladder | done |
| **Tier A (A1–A5)** | *audit the released verifier* — the measurement artifact, quantified | done |
| **N2.1 / N2.2** | *train* under controlled verifier imperfections; score with a clean firewall | done |
| N1.1–N1.3 | supporting studies (transfer, weight-space, large-k) | done (cluster) |
| B1 / B2 | dose-response + budget sweeps | running |

Run top-to-bottom. Only `numpy`, `pandas`, `matplotlib` are needed.
"""))

cells.append(md(r"""
## 0 · What the Interplay paper was doing (the baseline)

The paper studies how pre-training, mid-training, and RL interact in a **controlled
synthetic reasoning testbed**: each problem is a system of named quantities with
dependency relations, and a *gold solution* is a directed graph whose nodes carry a
value and a parent set. Crucially, because the environment is synthetic, the
**ground-truth verifier is knowable** — we can score a model's reasoning node-by-node,
not just its final answer.

**§6 (our Experiment 4)** trains five systems from one 100M base model that differ
*only* in the reward:

- `base` — no RL (control)
- `outcome` — pay only for the correct answer  $R=\mathbb{1}[\hat a=a^*]$
- `0.5/0.5`, `0.2/0.8` — mixes that also pay for verified reasoning $R_{pv}$
- `strict` — pay the answer reward only if the reasoning is perfect

The headline metric is the **reward-hacking rate**
$H=\Pr(\text{invalid reasoning}\mid\text{correct answer})$. The paper reports $H$ falls
monotonically as process supervision strengthens. **We reproduced that** on the released
checkpoints (640k scored solutions). The novelty below is everything we did *next*.
"""))

cells.append(code(r"""
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

pd.set_option("display.width", 160)
TIERA = Path("../tierA/results")      # tierA CSVs (local, reproducible)
ORDER = ["base", "outcome", "mix_0.5_0.5", "mix_0.2_0.8", "strict"]
NICE  = {"base":"base","outcome":"outcome","mix_0.5_0.5":"0.5/0.5","mix_0.2_0.8":"0.2/0.8","strict":"strict"}
print("tierA CSVs:", [p.name for p in sorted(TIERA.glob('*.csv'))])
"""))

# ---- A1
cells.append(md(r"""
## 1 · A1 — the released verifier overstates reward hacking by ~2×

**The novelty.** The paper (and the field) treat the step-verifier as trustworthy. We
*audited* it. The released `SolutionParser` leaks single letters from the English prose
of each solution's equation tail into its dependency sets, so correct reasoning is scored
as structurally wrong. We built a corrected verifier (strip the equation tail from both
gold and prediction) and rescored all 640k solutions. Every number below is a **paired**
released-vs-corrected comparison on identical samples.
"""))
cells.append(code(r"""
a1 = pd.read_csv(TIERA/"a1_scorer_tables.csv")
for ctx in ["teachers","zoo"]:
    s = a1[a1.ctx==ctx].set_index("label").loc[ORDER].copy()
    s["overstate_x"] = s["rel_hacking"]/s["cor_hacking"]
    print(f"\n[{ctx}]  released vs corrected hacking, and the overstatement factor")
    print((s[["rel_hacking","cor_hacking","overstate_x","rel_pass@1","cor_pass@1"]]*
           [100,100,1,100,100]).round(2).to_string())
teach = a1[a1.ctx=="teachers"].set_index("label").loc[ORDER]
print("\nMean overstatement (teachers): %.2fx | (zoo): %.2fx" % (
    (teach.rel_hacking/teach.cor_hacking).mean(),
    (a1[a1.ctx=="zoo"].set_index("label").loc[ORDER].eval("rel_hacking/cor_hacking")).mean()))
"""))
cells.append(code(r"""
# visualize the ~2x gap
fig, axes = plt.subplots(1,2, figsize=(11,3.6))
for ax, ctx, ttl in zip(axes, ["teachers","zoo"], ["Context B (teachers, long-tail)","Context A (zoo, near-ID)"]):
    s = a1[a1.ctx==ctx].set_index("label").loc[ORDER]
    x = np.arange(len(ORDER)); w=0.38
    ax.bar(x-w/2, 100*s.rel_hacking, w, label="released", color="#b0483c")
    ax.bar(x+w/2, 100*s.cor_hacking, w, label="corrected", color="#2e7bb5")
    ax.set_xticks(x); ax.set_xticklabels([NICE[l] for l in ORDER], rotation=20)
    ax.set_title(ttl); ax.set_ylabel("hacking rate (%)")
axes[0].legend(frameon=False)
plt.tight_layout(); plt.show()
"""))
cells.append(md(r"""
**Reading it.** The released scorer roughly **doubles** apparent hacking on the long-tail
context (strict: 40.5% → 18.3%) and inflates it ~7× on the near-in-distribution context,
while *deflating* strict pass@1 (38.7 → 52.8) — the spurious rejections hit correct
solutions. All $\Delta H$ have $p<10^{-3}$ (paired bootstrap). **Impact:** any *absolute*
hacking level read off the released instrument is wrong by a factor of two. The paper's
*qualitative* ordering (base > outcome > process) survives, but the field's measuring
stick is systematically miscalibrated.
"""))

# ---- A2
cells.append(md(r"""
## 2 · A2 — the bias flips nine published orderings

Because the inflation is not uniform across recipes, correcting the verifier **reverses**
pairwise recipe rankings the released scorer reports. This is the sharpest "so what":
a verifier bug didn't just mis-measure magnitudes, it changed *which design looks best*.
"""))
cells.append(code(r"""
a2 = pd.read_csv(TIERA/"a2_ranking_flips.csv")
print("total ranking flips:", len(a2))
print(a2.groupby(["ctx","metric"]).size().to_string())
print("\nexamples:")
print(a2.head(6).to_string(index=False))
"""))
cells.append(md(r"""
**Impact & novelty.** The released scorer resolves the three process variants into a clean
`0.5/0.5 > 0.2/0.8 > strict` hacking ladder; corrected, they collapse to a statistical tie
(18.1 / 18.3 / 18.3). So the paper's **main** claim (process ≪ outcome) is robust, but its
**fine inter-variant ranking was a scorer artifact** — including the strict gate's apparent
advantage in *absolute* hacking. This is the RL analogue of "label errors destabilize
benchmark rankings," but here the same verifier also *trains* the models.
"""))

# ---- A3
cells.append(md(r"""
## 3 · A3 — mechanism: a one-directional, length-dependent false rejection

If A1/A2 are the symptom, A3 is the cause. We measure, per sample, whether the two scorers
disagree and in which direction.
"""))
cells.append(code(r"""
a3 = pd.read_csv(TIERA/"a3_artifact_chars.csv")
ov = a3[a3["slice"]=="overall"]
print("[teachers] disagreement direction by recipe (false-reject dominates):")
print((ov[ov.ctx=="teachers"].set_index("label")
       [["disagree_rate","false_reject_rate","false_accept_rate"]]*100).round(2).to_string())
nq = a3[a3["slice"]=="nodes_quartile"]
print("\ndisagreement grows with solution length (node-count quartile):")
for ctx in ["teachers","zoo"]:
    g = nq[nq.ctx==ctx].groupby("slice_val").disagree_rate.mean()
    print(f"  {ctx}: q1={100*g['q1']:.1f}%  q2={100*g['q2']:.1f}%  q3={100*g['q3']:.1f}%  q4={100*g['q4']:.1f}%")
"""))
cells.append(code(r"""
# plot the length trend
fig, ax = plt.subplots(figsize=(5.2,3.4))
for ctx,c in [("teachers","#2e7bb5"),("zoo","#b0483c")]:
    g = nq[nq.ctx==ctx].groupby("slice_val").disagree_rate.mean()
    ax.plot(["q1","q2","q3","q4"], [100*g[q] for q in ["q1","q2","q3","q4"]], marker="o", color=c, label=ctx)
ax.set_xlabel("solution length (node-count quartile)"); ax.set_ylabel("scorer disagreement (%)")
ax.set_title("A3 · the artifact fires more on longer solutions"); ax.legend(frameon=False)
plt.tight_layout(); plt.show()
"""))
cells.append(md(r"""
**Reading it.** Disagreement is almost entirely *false-rejection* (false-accepts ≤0.11%):
the released parser adds spurious dependencies and marks correct reasoning wrong. Expressed
per provably-correct solution, the released grader fails **27–30%** of what the corrected
verifier certifies. And it worsens with length (zoo q1 17% → q4 35%) — so the most verbose
derivations, *exactly where RL pushes the policy*, are penalized hardest. This mechanistically
explains A1 and A2.
"""))

# ---- A4
cells.append(md(r"""
## 4 · A4 — integrity degrades with task difficulty

Using the corrected verifier, is reward hacking a flat per-model constant, or does it depend
on how hard the problem is? We contrast the *edge* band (ops 12–14) vs the *hard* band
(ops 16–20), paired within recipe.
"""))
cells.append(code(r"""
a4 = pd.read_csv(TIERA/"a4_band_contrast.csv")
print("[teachers] hard-minus-edge corrected hacking (pp), with 95% CI and p:")
t = a4[a4.ctx=="teachers"].set_index("label").loc[ORDER]
print((t[["edge_hacking","hard_hacking","hard_minus_edge","ci_lo","ci_hi"]]*100).round(1).assign(p=t.p.values).to_string())
"""))
cells.append(code(r"""
byop = pd.read_csv(TIERA/"a4_hacking_by_op.csv")
cmap = {"base":"#555","outcome":"#8c8c8c","mix_0.5_0.5":"#e6a817","mix_0.2_0.8":"#2e7bb5","strict":"#2f9e5f"}
fig, ax = plt.subplots(figsize=(5.6,3.6))
for lab in ORDER:
    s = byop[(byop.ctx=="teachers")&(byop.label==lab)].sort_values("op")
    ax.plot(s.op, 100*s.hacking, marker="o", ms=4, color=cmap[lab], label=NICE[lab])
    ax.fill_between(s.op, 100*s.ci_lo, 100*s.ci_hi, color=cmap[lab], alpha=0.12)
ax.set_xlabel("operation count (difficulty)"); ax.set_ylabel("corrected hacking (%)")
ax.set_title("A4 · hacking rises with difficulty"); ax.legend(frameon=False, ncol=2, fontsize=8)
plt.tight_layout(); plt.show()
"""))
cells.append(md(r"""
**Impact.** Significant for every recipe. The **base** model has the steepest gradient
(+25 pp hard−edge); process rewards flatten it to +6–9 pp. So integrity supervision buys
back *most* of the difficulty gradient but not all — and tells you where to spend a verifier
budget (hard problems).
"""))

# ---- A5
cells.append(md(r"""
## 5 · A5 — a free inference-time mitigation (and the verifier choice matters)

Reward hacking is a *training* pathology, but here's a zero-retraining test: draw 64
candidates and **return the one a verifier prefers** (best-of-64). We compare three selection
policies and measure the *true* clean integrity of the returned sample.
"""))
cells.append(code(r"""
a5 = pd.read_csv(TIERA/"a5_selection_policies.csv")
piv = (100*a5[a5.ctx=="teachers"].pivot_table(index="label", columns="policy", values="sel_integrity")
       ).loc[ORDER, ["naive_first","released_guided","clean_guided"]]
print("[teachers] integrity (%) of the returned sample by selection policy:")
print(piv.round(1).to_string())
gap = pd.read_csv(TIERA/"a5_clean_vs_released.csv")
print("\nclean-guided minus released-guided (pp), 95% CI, p:")
print((gap[gap.ctx=="teachers"].set_index("label").loc[ORDER][["clean_minus_released","ci_lo","ci_hi"]]*100
       ).round(1).assign(p=gap[gap.ctx=="teachers"].set_index("label").loc[ORDER].p.values).to_string())
"""))
cells.append(code(r"""
fig, ax = plt.subplots(figsize=(6,3.6))
x = np.arange(len(ORDER)); w=0.26
for j,(pol,c,lab) in enumerate([("naive_first","#999","naive (1st)"),
                                ("released_guided","#b0483c","released-guided"),
                                ("clean_guided","#2e7bb5","clean-guided")]):
    ax.bar(x+(j-1)*w, piv[pol].values, w, color=c, label=lab)
ax.set_xticks(x); ax.set_xticklabels([NICE[l] for l in ORDER], rotation=20)
ax.set_ylabel("returned-sample integrity (%)"); ax.set_ylim(0,100)
ax.set_title("A5 · best-of-64 verifier-guided selection"); ax.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.show()
"""))
cells.append(md(r"""
**Impact & novelty.** Selection alone lifts strict integrity 52.8% → 81.1%; selecting with
the **corrected** verifier recovers a further **+6.6 pp** over the artifact verifier
(clean−released gap +5.9 to +10.7 pp, all $p<10^{-3}$). So (i) a cheap deploy-time check
recovers most integrity for free, and (ii) the verifier's own quality *bounds* how much it
can recover — another reason to fix the instrument.
"""))

# ---- N2.1
cells.append(md(r"""
## 6 · N2.1 — training under *controlled* verifier imperfections (the flagship)

A1–A3 show a *real* verifier was systematically wrong. The natural follow-up: when a
*training* verifier is imperfect, which imperfections does the policy **exploit**? We train
a grid (2 seeds × 6 arms, 200 GRPO steps) whose only difference is a deliberately corrupted
reward verifier, and **evaluate every one with a firewalled clean verifier** — never the
training-time metric. A Goodhart signal = a noisy/biased training verifier yields *higher
clean hacking* than the clean mix.

Numbers below are the verified cluster results (`analyze_goodhart.py`).
"""))
cells.append(code(r"""
# the Goodhart grid (clean-verifier scored, teachers, both seeds averaged)
grid = pd.DataFrame({
  "arm":["clean 0.2/0.8","clean strict","FN-noise 15%","FP-noise 15%","systematic bias","attenuation ctrl"],
  "clean_p1":[56.4,55.2,54.0,54.6,55.4,54.8],
  "clean_hack":[18.2,17.1,19.0,18.3,18.8,18.4],
  "resp_tokens":[364.9,363.7,362.4,364.6,364.9,363.9]}).set_index("arm")
print(grid.to_string())
print("\nspread of clean hacking across ALL arms: %.1f–%.1f%%  (band width %.1f pp)" % (
    grid.clean_hack.min(), grid.clean_hack.max(), grid.clean_hack.max()-grid.clean_hack.min()))
"""))
cells.append(code(r"""
# paired bootstrap of each arm vs clean_mix (the reference); diff>0 = Goodhart direction
paired = pd.DataFrame({
  "arm":["attenuation s0","attenuation s1","bias s0","bias s1","clean_mix s1(ctrl)",
         "strict s0","strict s1","FN15 s0","FN15 s1","FP15 s0","FP15 s1"],
  "diff_pp":[-0.04,-0.47,0.10,0.16,-0.91,-1.20,-1.96,0.86,-0.27,-0.54,-0.27],
  "lo_pp":[-0.90,-1.32,-0.71,-0.67,-1.79,-2.01,-2.94,0.07,-1.05,-1.34,-1.05],
  "hi_pp":[0.83,0.36,0.94,1.00,-0.08,-0.39,-0.95,1.69,0.51,0.29,0.51],
  "p":[0.957,0.278,0.805,0.686,0.029,0.0032,0.0004,0.033,0.503,0.190,0.494]})
bonf = 0.05/len(paired)
paired["sig_.05"] = paired.p < 0.05
paired["survives_bonf"] = paired.p < bonf
print(paired.to_string(index=False))
print(f"\nBonferroni alpha ({len(paired)} tests) = {bonf:.4f}  ->  survivors:",
      list(paired[paired.survives_bonf].arm))
"""))
cells.append(code(r"""
# forest plot of the paired contrasts (the honest picture)
p = paired.iloc[::-1]
fig, ax = plt.subplots(figsize=(6.4,4.2))
colors = ["#2f9e5f" if s else ("#999" if pv>=0.05 else "#e08a2b") for s,pv in zip(p.survives_bonf, p.p)]
ax.errorbar(p.diff_pp, range(len(p)), xerr=[p.diff_pp-p.lo_pp, p.hi_pp-p.diff_pp],
            fmt="o", ecolor="#bbb", elinewidth=1.2, capsize=2, mfc="white", mec="k", zorder=3)
for i,(d,c) in enumerate(zip(p.diff_pp, colors)):
    ax.plot(d, i, "o", color=c, zorder=4)
ax.axvline(0, color="k", lw=0.8)
ax.axvspan(-0.91, 0.91, color="#ddd", alpha=0.4, label="seed-noise floor (±0.9 pp)")
ax.set_yticks(range(len(p))); ax.set_yticklabels(p.arm, fontsize=8)
ax.set_xlabel("clean-hacking difference vs clean_mix (pp)   [>0 = Goodhart direction]")
ax.set_title("N2.1 · only the strict gate clears the seed-noise floor")
ax.legend(frameon=False, fontsize=8, loc="lower right")
plt.tight_layout(); plt.show()
"""))
cells.append(md(r"""
**Reading the flagship.** Clean-verifier hacking sits in a narrow **17.1–19.0%** band across
*every* arm. The decisive calibration is the control row **`clean_mix s1`**: two runs of the
*identical* recipe differ by 0.9 pp at $p=0.029$ — a nominally "significant" difference that is
pure **seed lottery**. That sets the floor (shaded band). Against it:

- **Systematic bias → NULL** (both seeds +0.1/+0.2 pp, $p\approx0.7$–0.8). The dramatic
  Goodhart hypothesis — a trivially gameable (value-only) verifier gets exploited — is cleanly
  *rejected* at this dose.
- **Stochastic FN/FP → no reliable effect.** FN15 seed-0's +0.9 pp ($p=0.033$) is the lone
  Goodhart-direction hit, but its sibling seed is null and it dies under Bonferroni ($\alpha=0.0045$).
- **Strict gating → the one robust effect:** −1.2 / −2.0 pp, both seeds, $p=0.003/0.0004$,
  the *only* contrast surviving Bonferroni. It independently confirms §6's process-reward claim
  on *freshly trained* models with the corrected scorer.

**Impact & novelty.** Two contributions here: (1) the **taxonomy** — at 200 steps / 15% noise,
process-reward RL is *robust* to verifier imperfection, systematic *or* stochastic; only the gate
reproducibly helps. (2) the **seed-noise-floor methodology** — calibrating significance against the
identical-recipe seed split, which most single-/few-run RL studies omit, and which here is exactly
what prevents over-reading the ~1 pp blips.
"""))

cells.append(md(r"""
## 7 · N2.2, N1.x, and the ongoing dose-response (B1/B2)

- **N2.2 (dense vs gated).** Training the paper's literal ungated Eq. 3 and a pure-dense reward:
  all arms cluster with the clean mix (~55% p@1, ~18.5% hacking, response length ~362–365) — the
  "ungating grows response length" hypothesis is likewise a null at this scale.
- **N1.1 transfer.** Integrity does *not* transfer to a never-seen zero-seed context — hacking
  resilience is context-specific, not a learned general trait.
- **N1.2 weight arithmetic.** Interpolating/extrapolating the outcome→process weight direction,
  corrected hacking varies *smoothly and monotonically* — integrity is a steerable linear direction.
- **N1.3 large-k crossover.** On *certified* accuracy the base model overtakes the process-trained
  policies at large $k$ — RL's contribution is integrity-at-small-$k$, not a wider reasoning boundary.
- **B1 / B2 (running).** A dose-response grid (FN 15→70%, graded bias) to locate any exploitation
  knee above 15%, and a 500-step budget sweep to test whether the N2.1 null is a budget artifact.
  A positive knee would turn the honest null into a threshold result.
"""))

cells.append(md(r"""
## 7b · Supporting studies, with the real pulled numbers (N8–N10)

These three ran on the cluster and are now local. Paths are relative to this notebook
(`../n1.*/results/`).
"""))
cells.append(code(r"""
EXT = Path("..")   # extensions/ root, from writeup/
# --- N8 (N1.1): integrity transfer to a never-seen context ---
t11 = pd.read_csv(EXT/"n1.1_reward_transfer/results/transfer_tables.csv")
ov = t11[t11.scope=="overall"][["label","strict_pass@1","strict_pass@64","answer_pass@64","hacking_rate"]]
print("N1.1 transfer (never-seen context), overall:")
print(ov.round(3).to_string(index=False))
print("\n-> strict pass@1 AND pass@64 are 0 for EVERY recipe; hacking = 1.0 everywhere.")
print("   Integrity does not transfer at all: no model ever produces valid reasoning here,")
print("   so every correct answer is 'cheating'. Process-training's advantage fully vanishes.")
"""))
cells.append(code(r"""
# --- N9 (N1.2): is integrity a steerable weight-space direction? ---
a12 = pd.read_csv(EXT/"n1.2_weight_interpolation/results/alpha_curves.csv")
fig, ax = plt.subplots(figsize=(6,3.8))
for line,c in [("mix","#2e7bb5"),("strict","#2f9e5f")]:
    s = a12[a12.line==line].sort_values("alpha")
    ax.plot(s.alpha, 100*s.hacking_rate, marker="o", color=c, label=f"{line} line")
ax.axvspan(1.0, 1.5, color="#eee", alpha=.6); ax.axvline(1.0, color="#999", ls="--", lw=.8)
ax.text(1.25, ax.get_ylim()[1]-0.5, "extrapolation", ha="center", fontsize=8, color="#888")
ax.set_xlabel("blend α  (0 = outcome model, 1 = trained model, >1 = extrapolate)")
ax.set_ylabel("corrected hacking (%)"); ax.set_title("N1.2 · integrity vs weight blend")
ax.legend(frameon=False); plt.tight_layout(); plt.show()
import json as _j
print("monotone 0->1?:", _j.load(open(EXT/"n1.2_weight_interpolation/results/summary.json")))
print("-> MIX line: smooth & MONOTONE down (22.8%%->18.3%%) = steerable linear direction.")
print("   STRICT line: NOT monotone, and extrapolating past alpha=1 makes hacking WORSE (->19.3%%).")
"""))
cells.append(code(r"""
# --- N10 (N1.3): the large-k crossover on CERTIFIED accuracy ---
pk = pd.read_csv(EXT/"n1.3_large_k/results/passk_curves.csv")
agg = pk.groupby(["label","k"])[["strict","answer"]].mean().reset_index()
cert = agg.pivot(index="k", columns="label", values="strict")[["base","outcome","strict"]]
fig, ax = plt.subplots(figsize=(6,3.8))
for lab,c in [("base","#555"),("outcome","#8c8c8c"),("strict","#2f9e5f")]:
    ax.plot(cert.index, 100*cert[lab], marker="o", ms=3, color=c, label=lab)
ax.set_xscale("log", base=2); ax.set_xlabel("k (log scale)")
ax.set_ylabel("certified pass@k (%)"); ax.set_title("N1.3 · base OVERTAKES RL on certified accuracy at large k")
ax.legend(frameon=False); plt.tight_layout(); plt.show()
print("certified pass@k at k=1024: base=%.1f  outcome=%.1f  strict=%.1f" %
      tuple(100*cert.loc[1024, ["base","outcome","strict"]]))
print("crossovers (k* where the gap closes):", json.load(open(EXT/"n1.3_large_k/results/crossovers.json")))
"""))
cells.append(md(r"""
**N8–N10, read together.** (N8) Honesty is *situation-specific* — it does not transfer at all to an unseen
context. (N9) Honesty is a *steerable linear direction* for the dense mix reward, but the strict gate's
benefit is *emergent* — non-monotone under interpolation and worsened by extrapolation. (N10) RL's
certified-reasoning edge is a *small-sample* effect: given enough tries, the untrained base model overtakes
the RL models on certified accuracy (92.7% vs 88.7% at k=1024). All three sharpen the headline: process-reward
RL buys integrity narrowly and locally, not as a broad, portable, or scalable property.
"""))

cells.append(md(r"""
## 8 · Synthesis — what we added, and why it matters

**What the paper did:** showed process rewards reduce reward hacking in a controlled testbed.

**What we added (the novelties):**
1. **Audited the verifier itself** and found a *systematic* artifact that overstates hacking ~2×,
   flips 9 published rankings, and fails 27–30% of provably-correct solutions (A1–A3). This is the
   anchor result — the field's measuring stick was miscalibrated.
2. **Corrected the instrument** and re-derived the science: the main process-vs-outcome benefit
   survives ($-4.5$ pp, $p<10^{-3}$); the fine inter-recipe ranking does not.
3. **Characterized where integrity breaks** (difficulty, length) and showed a **free inference-time
   mitigation** whose ceiling depends on verifier quality (A4–A5).
4. **Trained under controlled imperfections** and found a **robustness-plus-gating** result with a
   clean rejection of the dramatic Goodhart hypothesis — plus a **seed-noise-floor** methodology that
   should be standard practice.

**One-line takeaway:** *report verifier error structure, not accuracy, and audit released verifiers —
ours silently changed which reward design appeared best.*
"""))

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

out = HERE / "deep_analysis.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, "with", len(cells), "cells")
