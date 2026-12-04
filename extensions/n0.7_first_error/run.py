#!/usr/bin/env python3
"""N0.7 — First-error localization: do process rewards delay the first mistake?

For every sample, the corrected instrument (N0.4) records prefix_frac: the fraction
of the gold topological order realized correctly before the first divergence
(1.0 = whole gold graph correct). Claim under test: process rewards shift the first
error LATER in the derivation (a mechanistic refinement of the paper's Fig. 8 that
error *counts* cannot show).

Populations analyzed per (ctx, label, band):
  flawed samples (not corrected-perfect)       -> where does reasoning first break?
  genuinely-hacked samples (em=1, not perfect) -> same, among right-answer samples

Outputs: results/first_error.csv (+ per-population paired contrasts vs outcome in
results/summary.json)
Run: python run.py (CPU, ~1 min warm)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "common"))
import e4lib  # noqa: E402
import corrected_scorer as cs  # noqa: E402

RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)


def main() -> None:
    rows, per_prompt = [], {}
    for ctx in e4lib.CONTEXTS:
        for label in e4lib.LABELS:
            df = cs.corrected_run(ctx, label)
            flawed = df[~df.corr_perfect]
            hacked = df[(df.em == 1) & (~df.corr_perfect)]
            for scope, ops in [("overall", e4lib.OPS)] + list(e4lib.BANDS.items()):
                f = flawed[flawed.op.isin(ops)]
                h = hacked[hacked.op.isin(ops)]
                rows.append({
                    "ctx": ctx, "label": label, "scope": scope,
                    "mean_prefix_flawed": float(f.prefix_frac.mean()),
                    "median_prefix_flawed": float(f.prefix_frac.median()),
                    "mean_prefix_hacked": float(h.prefix_frac.mean()) if len(h) else float("nan"),
                    "share_immediate_fail": float((f.prefix_frac == 0).mean()),
                    "n_flawed": len(f), "n_hacked": len(h),
                })
            # per-prompt mean prefix over flawed samples (for paired tests)
            pp = (flawed.groupby(["op", "idx"])["prefix_frac"].mean()
                  .rename("prefix").reset_index())
            per_prompt[(ctx, label)] = pp
            print(f"[n0.7] {ctx}/{label}: flawed={len(flawed)}, "
                  f"mean prefix={flawed.prefix_frac.mean():.3f}")

    tables = pd.DataFrame(rows)
    tables.to_csv(RESULTS / "first_error.csv", index=False)

    paired = []
    for ctx in e4lib.CONTEXTS:
        base = per_prompt[(ctx, "outcome")]
        for label in e4lib.LABELS:
            if label == "outcome":
                continue
            m = base.merge(per_prompt[(ctx, label)], on=["op", "idx"],
                           suffixes=("_out", "_oth"))
            if len(m) < 50:
                continue
            d = e4lib.paired_diff_ci(m["prefix_oth"].to_numpy(float),
                                     m["prefix_out"].to_numpy(float),
                                     np.mean, seed=17)
            paired.append({"ctx": ctx, "comparison": f"{label} - outcome",
                           "metric": "mean prefix_frac of flawed samples",
                           "n_shared_prompts": len(m), **d})
    (RESULTS / "summary.json").write_text(json.dumps({"paired_vs_outcome": paired}, indent=2))

    print("\n=== N0.7 mean first-error position among flawed samples (overall) ===")
    ov = tables[tables.scope == "overall"].pivot_table(
        index="ctx", columns="label", values="mean_prefix_flawed")
    print(ov[[c for c in e4lib.LABELS if c in ov.columns]].round(3).to_string())
    print(f"[n0.7] wrote {RESULTS}/first_error.csv, summary.json")


if __name__ == "__main__":
    main()
