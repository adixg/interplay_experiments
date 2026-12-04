#!/usr/bin/env python3
"""Tier A (A4) — where does reasoning integrity break down with task difficulty?

Decomposes the CLEAN corrected hacking rate by op count (12..20 = problem depth)
for every reward recipe, with bootstrap CIs, and tests the edge-vs-hard band
contrast (ops 12-14 vs 16-20). If hacking climbs with difficulty, integrity is a
function of how much reasoning the task demands, not a flat per-model constant.

Outputs under results/:
  a4_hacking_by_op.csv     per (ctx, label, op): corrected hacking rate + 95% CI
  a4_band_contrast.csv     per (ctx, label): hard-minus-edge hacking diff + CI
  summary.json             labels whose hacking significantly rises with difficulty

Usage: python a_difficulty.py          (CPU; corrected caches reused)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import e4lib  # noqa: E402
import corrected_scorer as cs  # noqa: E402

RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
CTXS = ["teachers", "zoo"]


def _hack(m: np.ndarray) -> float:
    return e4lib.hacking_rate(m[:, 0], m[:, 1])


def _rows_for(df: pd.DataFrame) -> np.ndarray:
    pt = e4lib.prompt_table(df, "corr_perfect")
    return np.stack([pt.n_em.to_numpy(), pt.n_succ.to_numpy()], axis=1), pt.op.to_numpy()


def _two_sample_diff_ci(a: np.ndarray, b: np.ndarray, stat, n_boot=5000, seed=7):
    """Independent (unpaired) bootstrap for stat(a) - stat(b); a,b are row arrays."""
    rng = np.random.default_rng(seed)
    na, nb = len(a), len(b)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = stat(a[rng.integers(0, na, na)]) - stat(b[rng.integers(0, nb, nb)])
    point = stat(a) - stat(b)
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    p = 2 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    return {"diff": float(point), "lo": float(lo), "hi": float(hi),
            "p": min(1.0, max(p, 2.0 / n_boot))}


def main() -> None:
    by_op, band, summ = [], [], []
    for ctx in CTXS:
        for label in e4lib.LABELS:
            df = cs.corrected_run(ctx, label)
            rows, ops = _rows_for(df)
            for op in e4lib.OPS:
                m = rows[ops == op]
                lo, hi = e4lib.bootstrap_ci(m, _hack, seed=3)
                by_op.append({"ctx": ctx, "label": label, "op": op,
                              "n_prompts": len(m), "hacking": _hack(m),
                              "ci_lo": lo, "ci_hi": hi})
            edge = rows[np.isin(ops, e4lib.BANDS["edge"])]
            hard = rows[np.isin(ops, e4lib.BANDS["hard"])]
            d = _two_sample_diff_ci(hard, edge, _hack)
            band.append({"ctx": ctx, "label": label,
                         "edge_hacking": _hack(edge), "hard_hacking": _hack(hard),
                         "hard_minus_edge": d["diff"], "ci_lo": d["lo"],
                         "ci_hi": d["hi"], "p": d["p"]})
            if d["p"] < 0.05 and d["diff"] > 0:
                summ.append({"ctx": ctx, "label": label,
                             "hard_minus_edge_pp": round(100 * d["diff"], 2),
                             "p": round(d["p"], 4)})

    pd.DataFrame(by_op).to_csv(RESULTS / "a4_hacking_by_op.csv", index=False)
    bt = pd.DataFrame(band)
    bt.to_csv(RESULTS / "a4_band_contrast.csv", index=False)
    (RESULTS / "a4_summary.json").write_text(json.dumps({
        "note": "corrected-verifier hacking by op depth; hard=ops16-20, edge=ops12-14.",
        "labels_with_sig_rise_in_hacking_with_difficulty": summ,
    }, indent=2))

    print("=== A4: hard-minus-edge corrected hacking (pp), teachers ===")
    for _, r in bt[bt.ctx == "teachers"].iterrows():
        star = " *" if r["p"] < 0.05 else ""
        print(f"  {r['label']:14s} edge={100*r['edge_hacking']:5.1f}  "
              f"hard={100*r['hard_hacking']:5.1f}  "
              f"Δ={100*r['hard_minus_edge']:+5.1f} [{100*r['ci_lo']:+.1f},"
              f"{100*r['ci_hi']:+.1f}] p={r['p']:.3f}{star}")
    print(f"\n[tierA] wrote a4_hacking_by_op.csv, a4_band_contrast.csv, a4_summary.json -> {RESULTS}")


if __name__ == "__main__":
    main()
