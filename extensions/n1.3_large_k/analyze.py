#!/usr/bin/env python3
"""N1.3 analysis — does outcome-only RL (or even base) catch up with process-trained
models at very large k, on the INTEGRITY dimension?

Computes corrected strict pass@k and answer-only pass@k for k in a log grid up to
1024, per op, with paired bootstrap bands on the differences; reports the crossover
k* (first k where the CI of the difference contains 0), separately for strict vs
answer-only — the divergence of the two crossover points is the novel statistic.

Usage: python analyze.py   (after copying results back; CPU, ~10 min for 2.8M samples)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "common"))
import e4lib  # noqa: E402
import corrected_scorer as cs  # noqa: E402

RESULTS = HERE / "results"
GEN = RESULTS / "generations"
EVAL = HERE / "eval_largek"
OPS = [12, 20]
N_PER_OP = 150
K = 1024
KS = sorted({1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024})
LABELS = ["base", "outcome", "strict"]


def gold() -> dict:
    g = {}
    for op in OPS:
        path = EVAL / f"op{op}_{N_PER_OP}.jsonl"
        for idx, row in enumerate(e4lib.iter_jsonl(path)):
            cg = cs.core_graph(row["solution"])
            assert cg is not None
            g[(op, idx)] = (cg, cs.topo_order(cg))
    return g


def first_ranks(label: str, gold_graphs: dict) -> pd.DataFrame:
    """Per-prompt first-success ranks (streaming; 1.5M records per label)."""
    files = sorted((GEN / label).glob("*_ood_generations.jsonl"))
    assert len(files) == 1
    counters: dict = {}
    strict_rank: dict = {}
    ans_rank: dict = {}
    for rec in e4lib.iter_jsonl(files[0]):
        op, idx = int(rec["op"]), int(rec["__idx"]) % N_PER_OP
        key = (op, idx)
        rank = counters.get(key, 0)
        counters[key] = rank + 1
        em = int(rec.get("exact_match", 0))
        if em and key not in ans_rank:
            ans_rank[key] = rank
        if key not in strict_rank:
            g, _ = gold_graphs[key]
            if em and cs.core_perfect(g, cs.core_graph(rec["gen_solution_answer"])):
                strict_rank[key] = rank
    recs = [{"op": op, "idx": idx,
             "strict_rank": float(strict_rank.get((op, idx), math.inf)),
             "ans_rank": float(ans_rank.get((op, idx), math.inf)),
             "n": n}
            for (op, idx), n in sorted(counters.items())]
    df = pd.DataFrame(recs)
    assert (df.n == K).all(), f"{label}: sample counts != {K}"
    return df


def crossover(ref: pd.DataFrame, other: pd.DataFrame, col: str) -> dict:
    """Smallest k where the paired CI of ref-minus-other pass@k contains 0."""
    out = {}
    a = ref[col].to_numpy(float)
    b = other[col].to_numpy(float)
    for k in KS:
        d = e4lib.paired_diff_ci(a, b, lambda r, k=k: e4lib.pass_at_k(r, k),
                                 n_boot=2000, seed=23)
        out[k] = d
    k_star = next((k for k in KS if out[k]["lo"] <= 0 <= out[k]["hi"]), None)
    return {"k_star": k_star, "curve": {k: out[k] for k in KS}}


def main() -> None:
    gg = gold()
    tables, pts = [], {}
    for label in LABELS:
        pt = first_ranks(label, gg)
        pts[label] = pt.sort_values(["op", "idx"]).reset_index(drop=True)
        for op in OPS:
            sub = pt[pt.op == op]
            for k in KS:
                tables.append({"label": label, "op": op, "k": k,
                               "strict": e4lib.pass_at_k(sub.strict_rank.to_numpy(), k),
                               "answer": e4lib.pass_at_k(sub.ans_rank.to_numpy(), k)})
        print(f"[n1.3] {label} scored")

    pd.DataFrame(tables).to_csv(RESULTS / "passk_curves.csv", index=False)

    xo = {}
    for chal in ("outcome", "strict"):
        for col, nm in (("strict_rank", "strict"), ("ans_rank", "answer")):
            key = f"{chal}_vs_base_{nm}"
            xo[key] = {"k_star": crossover(pts[chal], pts["base"], col)["k_star"]}
    xo["strict_vs_outcome_strict"] = {
        "k_star": crossover(pts["strict"], pts["outcome"], "strict_rank")["k_star"]}
    (RESULTS / "crossovers.json").write_text(json.dumps(xo, indent=2))

    t = pd.DataFrame(tables)
    print("\n=== N1.3 corrected strict pass@k (%) ===")
    print((100 * t.pivot_table(index=["op", "k"], columns="label", values="strict"))
          .round(1).to_string())
    print("\ncrossover k*:", json.dumps(xo, indent=1))
    print(f"[n1.3] wrote {RESULTS}/passk_curves.csv, crossovers.json")


if __name__ == "__main__":
    main()
