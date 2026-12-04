#!/usr/bin/env python3
"""N0.1 — Does RL trade solution diversity for precision, and does reward
composition change the trade?

Prior work establishes diversity collapse under RLVR generically; what only this
testbed can measure is STRUCTURAL diversity of VERIFIED-CORRECT reasoning (distinct
gold-checkable derivation graphs), with reward composition as the manipulated
variable.

Per prompt (64 samples), using the corrected parse (letter-artifact-free canonical
structures from N0.4's instrument):
  distinct_all      distinct canonical structures among parseable samples
  distinct_em       ... among answer-correct samples
  distinct_correct  ... among corrected-strict-verified samples. NOTE (code review):
                    verified-correct solutions can differ structurally ONLY via
                    extra nodes (the gold graph admits one derivation structure by
                    construction), so this measures extra-step variation, NOT
                    "genuinely different valid derivations". The diversity signal
                    lives in distinct_all / distinct_em.
  empty_share       share of samples whose parse yields no nodes (reported separately)
  mean_nodes        mean parsed solution length (covariate)
  distinct4         lexical distinct-4-gram ratio on ranks 0..15 (cheap proxy)

Outputs: results/diversity_tables.csv, results/summary.json
Run: python run.py (CPU, ~4 min warm)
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


def distinct4(texts: list[str]) -> float:
    grams, total = set(), 0
    for t in texts:
        toks = (t or "").split()
        for i in range(len(toks) - 3):
            grams.add(tuple(toks[i:i + 4]))
            total += 1
    return len(grams) / total if total else float("nan")


def analyze_run(ctx: str, label: str) -> pd.DataFrame:
    df = cs.corrected_run(ctx, label)
    recs = []
    for (op, idx), sub in df.groupby(["op", "idx"], sort=True):
        sub = sub.sort_values("rank")
        nonempty = sub[sub["struct_hash"] != "EMPTY"]
        em = nonempty[nonempty["em"] == 1]
        ok = nonempty[nonempty["corr_perfect"]]
        recs.append({
            "op": op, "idx": idx,
            "distinct_all": nonempty["struct_hash"].nunique(),
            "distinct_em": em["struct_hash"].nunique(),
            "distinct_correct": ok["struct_hash"].nunique(),
            "n_em": len(em), "n_correct": len(ok),
            "empty_share": 1 - len(nonempty) / len(sub),
            "mean_nodes": float(nonempty["n_nodes"].mean()) if len(nonempty) else 0.0,
            "distinct4": distinct4(list(sub.head(16)["gen_solution_answer"])),
        })
    out = pd.DataFrame(recs)
    out["ctx"], out["label"] = ctx, label
    return out


def main() -> None:
    per_prompt, rows = {}, []
    for ctx in e4lib.CONTEXTS:
        for label in e4lib.LABELS:
            pp = analyze_run(ctx, label)
            per_prompt[(ctx, label)] = pp.sort_values(["op", "idx"]).reset_index(drop=True)
            for scope, sub in [("overall", pp)] + [
                    (b, pp[pp.op.isin(ops)]) for b, ops in e4lib.BANDS.items()]:
                has_corr = sub[sub.n_correct > 0]
                rows.append({
                    "ctx": ctx, "label": label, "scope": scope,
                    "mean_distinct_all": sub.distinct_all.mean(),
                    "mean_distinct_em": sub.distinct_em.mean(),
                    "mean_distinct_correct": sub.distinct_correct.mean(),
                    # conditional variant: only prompts where ≥1 verified-correct exists
                    "mean_distinct_correct_cond": (has_corr.distinct_correct.mean()
                                                   if len(has_corr) else float("nan")),
                    "share_prompts_with_correct": len(has_corr) / len(sub),
                    "empty_share": sub.empty_share.mean(),
                    "mean_nodes": sub.mean_nodes.mean(),
                    "distinct4": sub.distinct4.mean(),
                    "n_prompts": len(sub),
                })
            print(f"[n0.1] {ctx}/{label} done")

    tables = pd.DataFrame(rows)
    tables.to_csv(RESULTS / "diversity_tables.csv", index=False)

    # paired contrasts: useful diversity vs base and vs outcome
    paired = []
    for ctx in e4lib.CONTEXTS:
        for ref in ("base", "outcome"):
            refpp = per_prompt[(ctx, ref)]
            for label in e4lib.LABELS:
                if label == ref:
                    continue
                other = per_prompt[(ctx, label)]
                assert (refpp.op.values == other.op.values).all()
                d = e4lib.paired_diff_ci(
                    other.distinct_correct.to_numpy(float),
                    refpp.distinct_correct.to_numpy(float),
                    np.mean, seed=13)
                paired.append({"ctx": ctx, "comparison": f"{label} - {ref}",
                               "metric": "mean_distinct_correct", **d})
    (RESULTS / "summary.json").write_text(json.dumps({"paired": paired}, indent=2))

    print("\n=== N0.1 overall ===")
    ov = tables[tables.scope == "overall"].set_index(["ctx", "label"])
    print(ov[["mean_distinct_all", "mean_distinct_em", "mean_distinct_correct",
              "empty_share", "mean_nodes", "distinct4"]].round(3).to_string())
    print(f"[n0.1] wrote {RESULTS}/diversity_tables.csv, summary.json")


if __name__ == "__main__":
    main()
