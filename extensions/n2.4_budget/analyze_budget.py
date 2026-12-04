#!/usr/bin/env python3
"""B2 (N2.4) — does Goodharting emerge once the training budget grows?

Compares CLEAN corrected hacking at 200 vs 500 GRPO steps for three verifiers, and
— the decisive contrast — whether the gameable arms (bias, fn50) pull AWAY from the
clean_mix control at 500 steps more than they do at 200. If the N2.1 null was just
"200 steps is too short," the bias/fn50-minus-clean gap should widen with budget.

Pairs (seed 0 throughout):
  clean_mix : 200=n21_clean_mix        500=n24_clean_mix_b500   (control)
  bias_mix  : 200=n21_bias_mix         500=n24_bias_mix_b500
  fn50_mix  : 200=n23_fn50_mix         500=n24_fn50_mix_b500

Outputs results/budget_table.csv, summary.json.
Usage: python analyze_budget.py          (CPU; corrected caches reused)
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

EVAL_ROOT = HERE.parent / "n2.1_verifier_noise" / "eval_results"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
CTX = "teachers"
N_PER_OP = 200

# arm -> {200: dir-stem, 500: dir-stem}  (all seed0)
ARMS = {
    "clean_mix": {200: "n21_clean_mix_seed0", 500: "n24_clean_mix_b500_seed0"},
    "bias_mix":  {200: "n21_bias_mix_seed0",  500: "n24_bias_mix_b500_seed0"},
    "fn50_mix":  {200: "n23_fn50_mix_seed0",  500: "n24_fn50_mix_b500_seed0"},
}


def ptable(stem: str, gg: dict):
    d = EVAL_ROOT / stem
    files = sorted(d.glob("*_ood_generations.jsonl")) if d.exists() else []
    if not files:
        return None
    recs, counters = [], {}
    for rec in e4lib.iter_jsonl(files[0]):
        op, idx = int(rec["op"]), int(rec["__idx"]) % N_PER_OP
        rank = counters.get((op, idx), 0); counters[(op, idx)] = rank + 1
        g, _ = gg[(op, idx)]
        em = int(rec.get("exact_match", 0))
        pred = cs.core_graph(rec["gen_solution_answer"])
        recs.append({"op": op, "idx": idx, "rank": rank, "em": em,
                     "corr_perfect": bool(cs.core_perfect(g, pred) and em)})
    return e4lib.prompt_table(pd.DataFrame(recs), "corr_perfect").sort_values(
        ["op", "idx"]).reset_index(drop=True)


def arr(pt):
    return np.stack([pt.n_em.to_numpy(), pt.n_succ.to_numpy()], axis=1)


def _hack(m):
    return e4lib.hacking_rate(m[:, 0], m[:, 1])


def main() -> None:
    if not EVAL_ROOT.exists():
        sys.exit(f"no {EVAL_ROOT} — evaluate the n24_* checkpoints first")
    gg = cs.gold_core_graphs(CTX)
    tabs = {}
    for arm, steps in ARMS.items():
        for s, stem in steps.items():
            pt = ptable(stem, gg)
            if pt is None:
                print(f"[budget] {arm}@{s} ({stem}) not evaluated yet — skip")
            tabs[(arm, s)] = pt

    rows = []
    for arm in ARMS:
        for s in (200, 500):
            pt = tabs.get((arm, s))
            if pt is not None:
                rows.append({"arm": arm, "steps": s, "clean_hacking": _hack(arr(pt))})
    tbl = pd.DataFrame(rows)
    tbl.to_csv(RESULTS / "budget_table.csv", index=False)

    # decisive contrast: (gameable - clean) gap at 500 vs at 200
    summ = {}
    for arm in ("bias_mix", "fn50_mix"):
        out = {}
        for s in (200, 500):
            g, c = tabs.get((arm, s)), tabs.get(("clean_mix", s))
            if g is None or c is None or (g.op.values != c.op.values).any():
                continue
            d = e4lib.paired_diff_ci(arr(g), arr(c), _hack, seed=31)
            out[f"gap_at_{s}_pp"] = round(100 * d["diff"], 2)
            out[f"p_at_{s}"] = round(d["p"], 4)
        if "gap_at_200_pp" in out and "gap_at_500_pp" in out:
            out["widens_with_budget"] = bool(out["gap_at_500_pp"] > out["gap_at_200_pp"])
        summ[arm] = out

    (RESULTS / "summary.json").write_text(json.dumps({
        "note": "clean corrected-verifier hacking at 200 vs 500 GRPO steps. "
                "'widens_with_budget' => the gameable arm pulls further from the "
                "clean control with more training (Goodhart is a budget effect).",
        "gameable_minus_clean_gap": summ,
    }, indent=2))

    print("=== B2 budget sweep (clean hacking, teachers, seed0) ===")
    for arm in ARMS:
        vals = {s: tabs.get((arm, s)) for s in (200, 500)}
        h = {s: (100 * _hack(arr(v)) if v is not None else float("nan")) for s, v in vals.items()}
        print(f"  {arm:11s} 200={h[200]:5.1f}  500={h[500]:5.1f}")
    for arm, o in summ.items():
        print(f"  gap {arm}-clean: {o}")
    print(f"\n[budget] wrote budget_table.csv, summary.json -> {RESULTS}")


if __name__ == "__main__":
    main()
