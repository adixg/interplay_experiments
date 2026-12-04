#!/usr/bin/env python3
"""N1.1 analysis — does reasoning INTEGRITY transfer to a never-seen context?

Run after generate.sbatch results are copied to results/generations/<label>/.
All scoring is local: the corrected ("verifier v2") instrument on the
movie_festival_awards gold solutions, plus the original-style scorer for appendix
comparison. Headline: the hacking-rate ladder on a 0%-exposure context, with the
answer-only-vs-strict gap as "hacking under transfer".

Also runs the garble check mandated by the design review: share of empty extracted
answers / empty parses, plus 20 raw generations dumped for eyeballing.

Usage: python analyze.py   (CPU, ~4 min)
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
EVAL = HERE / "eval_movie"          # symlinked/downloaded val files (op{4..20}_200.jsonl)
OPS = [4, 8, 12, 16, 20]
BANDS = {"seen-difficulty (op 4-12)": [4, 8, 12], "hard (op 16-20)": [16, 20]}
N_PER_OP = 200


def load_val(op: int) -> list[dict]:
    path = EVAL / f"op{op}_200.jsonl"
    if not path.exists():  # local copy fallback
        path = HERE / "data" / f"op{op}_200.jsonl"
    return list(e4lib.iter_jsonl(path))


def gold_graphs() -> dict:
    gold = {}
    for op in OPS:
        for idx, row in enumerate(load_val(op)):
            g = cs.core_graph(row["solution"])
            if g is None:
                raise RuntimeError(f"gold unparseable: movie op{op} idx{idx}")
            gold[(op, idx)] = (g, cs.topo_order(g))
    return gold


def load_label(label: str, gold: dict) -> pd.DataFrame:
    files = sorted((GEN / label).glob("*_ood_generations.jsonl"))
    assert len(files) == 1, f"expected one generations file for {label}, got {files}"
    recs, counters = [], {}
    for rec in e4lib.iter_jsonl(files[0]):
        op, idx = int(rec["op"]), int(rec["__idx"]) % N_PER_OP
        rank = counters.get((op, idx), 0)
        counters[(op, idx)] = rank + 1
        pred = cs.core_graph(rec["gen_solution_answer"])
        g, _ = gold[(op, idx)]
        em = int(rec.get("exact_match", 0))
        recs.append({"op": op, "idx": idx, "rank": rank, "em": em,
                     "empty_answer": int(not str(rec.get("gen_answer", "")).strip()),
                     "empty_parse": int(pred is None or not pred),
                     "corr_perfect": bool(cs.core_perfect(g, pred) and em),
                     "text": rec.get("gen_solution_answer", "")[:400]})
    return pd.DataFrame(recs)


def main() -> None:
    assert GEN.exists(), f"copy the cluster outputs to {GEN} first"
    gold = gold_graphs()
    rows, per_prompt = [], {}
    garble = {}
    for label in e4lib.LABELS:
        df = load_label(label, gold)
        garble[label] = {"empty_answer_share": float(df.empty_answer.mean()),
                         "empty_parse_share": float(df.empty_parse.mean())}
        (RESULTS / f"raw_dump_{label}.txt").write_text(
            "\n\n----\n\n".join(df.sample(20, random_state=0)["text"]))
        pt = e4lib.prompt_table(df, "corr_perfect")
        per_prompt[label] = pt.sort_values(["op", "idx"]).reset_index(drop=True)
        for scope, sub in [("overall", pt)] + [
                (b, pt[pt.op.isin(ops)]) for b, ops in BANDS.items()]:
            rows.append({
                "label": label, "scope": scope,
                "strict_pass@1": e4lib.pass_at_k(sub.succ_rank.to_numpy(), 1),
                "strict_pass@64": e4lib.pass_at_k(sub.succ_rank.to_numpy(), 64),
                "answer_pass@1": e4lib.pass_at_k(sub.ans_rank.to_numpy(), 1),
                "answer_pass@64": e4lib.pass_at_k(sub.ans_rank.to_numpy(), 64),
                "hacking_rate": e4lib.hacking_rate(sub.n_em.to_numpy(), sub.n_succ.to_numpy()),
                "gap@1": (e4lib.pass_at_k(sub.ans_rank.to_numpy(), 1)
                          - e4lib.pass_at_k(sub.succ_rank.to_numpy(), 1)),
                "n_prompts": len(sub)})
        print(f"[n1.1] {label} scored")

    tables = pd.DataFrame(rows)
    tables.to_csv(RESULTS / "transfer_tables.csv", index=False)

    paired = []
    base = per_prompt["outcome"]
    for label in e4lib.LABELS:
        if label == "outcome":
            continue
        other = per_prompt[label]
        assert (base.op.values == other.op.values).all()
        a = np.stack([other.n_em, other.n_succ], axis=1)
        b = np.stack([base.n_em, base.n_succ], axis=1)
        stat = lambda m: e4lib.hacking_rate(m[:, 0], m[:, 1])  # noqa: E731
        paired.append({"comparison": f"{label} - outcome", "metric": "hacking_rate",
                       **e4lib.paired_diff_ci(a, b, stat, seed=19)})
    (RESULTS / "summary.json").write_text(json.dumps(
        {"garble_check": garble, "paired_hacking_vs_outcome": paired}, indent=2))

    print("\n=== N1.1 movie_festival (never seen) — overall ===")
    print((100 * tables[tables.scope == "overall"]
           .set_index("label")[["strict_pass@1", "strict_pass@64",
                                "answer_pass@1", "hacking_rate", "gap@1"]])
          .round(1).to_string())
    print("\ngarble check:", json.dumps(garble, indent=1))
    print(f"[n1.1] wrote {RESULTS}/transfer_tables.csv, summary.json")


if __name__ == "__main__":
    main()
