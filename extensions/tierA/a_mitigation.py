#!/usr/bin/env python3
"""Tier A (A5) — inference-time verifier-guided selection as a (free) mitigation.

Reward hacking is a *training* pathology, but a cheap test is: at inference, if we
draw k=64 candidates and return the one a verifier likes best, how clean is the
returned answer — and does the CHOICE of verifier matter? We compare three
selection policies per prompt, then measure the TRUE clean integrity of the pick:

  naive_first     return sample rank 0 (no selection) — the honest baseline
  released_guided prefer a sample the RELEASED (artifact) verifier calls perfect,
                  else any answer-correct sample, else rank 0
  clean_guided    prefer a sample the CORRECTED verifier calls perfect,
                  else any answer-correct sample, else rank 0

For each policy we report, over prompts:
  sel_answer_acc  P(selected sample is answer-correct)
  sel_integrity   P(selected sample is corrected-perfect)   <- the thing that matters
  sel_hacking     P(selected is answer-correct but NOT corrected-perfect)

If clean_guided integrity >> released_guided integrity, then fixing the verifier
at inference time alone recovers reasoning integrity for free — a deployable
mitigation that needs no retraining. Paired CIs on the clean-minus-released gap.

Outputs under results/:
  a5_selection_policies.csv   per (ctx, label, policy): the three rates
  a5_clean_vs_released.csv    per (ctx, label): clean_guided - released_guided gap + CI
  summary.json                headline integrity gains

Usage: python a_mitigation.py          (CPU; corrected caches reused)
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


def _select(sub: pd.DataFrame, pref_col: str) -> pd.Series:
    """Pick one sample: first by pref_col==True (lowest rank), else first em, else rank 0."""
    sub = sub.sort_values("rank")
    hit = sub[sub[pref_col].astype(bool)]
    if len(hit):
        return hit.iloc[0]
    em = sub[sub["em"].astype(bool)]
    if len(em):
        return em.iloc[0]
    return sub.iloc[0]


def _policy_picks(df: pd.DataFrame) -> dict:
    """Return per-prompt (em, corr_perfect) arrays for each selection policy."""
    policies = {"naive_first": None, "released_guided": "perfect",
                "clean_guided": "corr_perfect"}
    out = {p: {"em": [], "cp": []} for p in policies}
    for _, sub in df.groupby(["op", "idx"], sort=True):
        s0 = sub.sort_values("rank").iloc[0]
        out["naive_first"]["em"].append(int(s0["em"]))
        out["naive_first"]["cp"].append(int(bool(s0["corr_perfect"])))
        for pol, col in (("released_guided", "perfect"), ("clean_guided", "corr_perfect")):
            pick = _select(sub, col)
            out[pol]["em"].append(int(pick["em"]))
            out[pol]["cp"].append(int(bool(pick["corr_perfect"])))
    return {p: {k: np.asarray(v) for k, v in d.items()} for p, d in out.items()}


def _rates(em: np.ndarray, cp: np.ndarray) -> dict:
    return {"sel_answer_acc": float(em.mean()),
            "sel_integrity": float(cp.mean()),
            "sel_hacking": float(((em == 1) & (cp == 0)).sum() / max(1, em.sum()))}


def main() -> None:
    rows, gaps, summ = [], [], []
    for ctx in CTXS:
        for label in e4lib.LABELS:
            df = cs.corrected_run(ctx, label)
            picks = _policy_picks(df)
            for pol, d in picks.items():
                rows.append({"ctx": ctx, "label": label, "policy": pol, **_rates(d["em"], d["cp"])})
            # paired gap: clean_guided integrity - released_guided integrity (per prompt)
            cg, rg = picks["clean_guided"]["cp"], picks["released_guided"]["cp"]
            d = e4lib.paired_diff_ci(cg, rg, lambda x: float(x.mean()), seed=13)
            gaps.append({"ctx": ctx, "label": label,
                         "clean_integrity": float(cg.mean()),
                         "released_integrity": float(rg.mean()),
                         "clean_minus_released": d["diff"], "ci_lo": d["lo"],
                         "ci_hi": d["hi"], "p": d["p"]})
            if d["p"] < 0.05 and d["diff"] > 0:
                summ.append({"ctx": ctx, "label": label,
                             "integrity_gain_pp": round(100 * d["diff"], 2), "p": round(d["p"], 4)})

    pd.DataFrame(rows).to_csv(RESULTS / "a5_selection_policies.csv", index=False)
    gt = pd.DataFrame(gaps)
    gt.to_csv(RESULTS / "a5_clean_vs_released.csv", index=False)
    (RESULTS / "a5_summary.json").write_text(json.dumps({
        "note": "inference-time best-of-64 selection; integrity = corrected-perfect "
                "rate of the returned sample. clean_guided uses the corrected verifier "
                "to pick; released_guided uses the artifact verifier.",
        "clean_guided_beats_released_guided": summ,
    }, indent=2))

    print("=== A5: inference-time selection integrity (teachers) ===")
    rr = pd.DataFrame(rows)
    for label in e4lib.LABELS:
        s = rr[(rr.ctx == "teachers") & (rr.label == label)].set_index("policy")
        print(f"  {label:14s} integrity  naive={100*s.loc['naive_first','sel_integrity']:5.1f}  "
              f"released={100*s.loc['released_guided','sel_integrity']:5.1f}  "
              f"clean={100*s.loc['clean_guided','sel_integrity']:5.1f}")
    print(f"\n[tierA] wrote a5_selection_policies.csv, a5_clean_vs_released.csv, "
          f"a5_summary.json -> {RESULTS}")


if __name__ == "__main__":
    main()
