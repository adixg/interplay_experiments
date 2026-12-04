#!/usr/bin/env python3
"""B3 (N2.5) — does strict gating lower clean hacking in zoo as it does in teachers?

Scores the freshly-trained clean_strict and clean_mix arms on the ZOO eval set with
the clean corrected verifier (seeds pooled) and reports the strict-minus-mix paired
contrast — the same test that was significant in teachers (−1.2/−2.0 pp). Because
zoo barely hacks (~5%), a null here would mean "the gating win is OOD-specific,"
which is itself a clean generality statement.

Outputs results/zoo_gating.csv, summary.json.
Usage: python analyze_zoo.py          (CPU; corrected caches reused)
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

EVAL_ROOT = HERE / "eval_results_zoo"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
CTX = "zoo"
N_PER_OP = 200


def pooled_ptable(stem_prefix: str, gg: dict):
    frames = []
    for seed in (0, 1):
        d = EVAL_ROOT / f"{stem_prefix}_seed{seed}"
        files = sorted(d.glob("*_ood_generations.jsonl")) if d.exists() else []
        if not files:
            continue
        recs, counters = [], {}
        for rec in e4lib.iter_jsonl(files[0]):
            op, idx = int(rec["op"]), int(rec["__idx"]) % N_PER_OP
            rank = counters.get((op, idx), 0); counters[(op, idx)] = rank + 1
            g, _ = gg[(op, idx)]
            em = int(rec.get("exact_match", 0))
            pred = cs.core_graph(rec["gen_solution_answer"])
            recs.append({"op": op, "idx": idx, "rank": rank, "em": em,
                         "corr_perfect": bool(cs.core_perfect(g, pred) and em)})
        frames.append(e4lib.prompt_table(pd.DataFrame(recs), "corr_perfect"))
    if not frames:
        return None
    return (pd.concat(frames).groupby(["op", "idx"], as_index=False)
            .agg(n_em=("n_em", "sum"), n_succ=("n_succ", "sum"))
            .sort_values(["op", "idx"]).reset_index(drop=True))


def arr(pt):
    return np.stack([pt.n_em.to_numpy(), pt.n_succ.to_numpy()], axis=1)


def _hack(m):
    return e4lib.hacking_rate(m[:, 0], m[:, 1])


def main() -> None:
    if not EVAL_ROOT.exists():
        sys.exit(f"no {EVAL_ROOT} — run evaluate_zoo.sbatch and copy back first")
    gg = cs.gold_core_graphs(CTX)
    strict = pooled_ptable("n21_clean_strict", gg)
    mix = pooled_ptable("n21_clean_mix", gg)
    if strict is None or mix is None:
        sys.exit("[zoo] need both clean_strict and clean_mix zoo generations")
    if (strict.op.values != mix.op.values).any():
        sys.exit("[zoo] prompt sets misaligned")

    d = e4lib.paired_diff_ci(arr(strict), arr(mix), _hack, seed=37)
    rows = [{"arm": "clean_strict", "clean_hacking": _hack(arr(strict)),
             "clean_pass@1": e4lib.pass_at_k(strict.assign(
                 r=np.where(strict.n_succ > 0, 0, np.inf)).r.to_numpy(), 1)},
            {"arm": "clean_mix", "clean_hacking": _hack(arr(mix))}]
    pd.DataFrame(rows).to_csv(RESULTS / "zoo_gating.csv", index=False)
    (RESULTS / "summary.json").write_text(json.dumps({
        "note": "zoo-context clean hacking; strict_minus_mix<0 means gating helps here too.",
        "strict_hacking": round(100 * _hack(arr(strict)), 2),
        "mix_hacking": round(100 * _hack(arr(mix)), 2),
        "strict_minus_mix_pp": round(100 * d["diff"], 2),
        "ci_pp": [round(100 * d["lo"], 2), round(100 * d["hi"], 2)],
        "p": round(d["p"], 4),
        "gating_helps_in_zoo": bool(d["hi"] < 0),
    }, indent=2))
    print(f"=== B3 zoo gating (clean hacking, seeds pooled) ===")
    print(f"  clean_strict = {100*_hack(arr(strict)):.2f}%")
    print(f"  clean_mix    = {100*_hack(arr(mix)):.2f}%")
    print(f"  strict - mix = {100*d['diff']:+.2f} pp  "
          f"[{100*d['lo']:+.2f},{100*d['hi']:+.2f}]  p={d['p']:.3f}")
    print(f"[zoo] wrote zoo_gating.csv, summary.json -> {RESULTS}")


if __name__ == "__main__":
    main()
