#!/usr/bin/env python3
"""N1.2 analysis — is reasoning integrity a steerable direction in weight space?

Plots corrected hacking rate and strict/answer pass@1 vs alpha along two
independent reward-design lines (outcome->strict and outcome->mix_0.2_0.8), with
the released endpoints (alpha=0,1) taken from the E4 data. Monotone behavior on
BOTH lines is the pre-registered success criterion (defeats the single-seed
confound). Also tracks mean response tokens vs alpha as the degeneration canary.

Usage: python analyze.py   (after copying results/generations back; CPU ~4 min)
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
GEN = RESULTS / "generations"
CTX = "teachers"
ENDPOINT_LABEL = {"strict": "strict", "mix": "mix_0.2_0.8"}


def score_generations(gen_dir: Path, gold: dict) -> pd.DataFrame:
    files = sorted(gen_dir.glob("*_ood_generations.jsonl"))
    assert len(files) == 1, f"expected one generations file in {gen_dir}"
    recs, counters = [], {}
    for rec in e4lib.iter_jsonl(files[0]):
        op, idx = int(rec["op"]), int(rec["__idx"]) % e4lib.N_PER_OP
        rank = counters.get((op, idx), 0)
        counters[(op, idx)] = rank + 1
        g, _ = gold[(op, idx)]
        pred = cs.core_graph(rec["gen_solution_answer"])
        em = int(rec.get("exact_match", 0))
        recs.append({"op": op, "idx": idx, "rank": rank, "em": em,
                     "resp_tokens": int(rec.get("resp_tokens", 0)),
                     "corr_perfect": bool(cs.core_perfect(g, pred) and em)})
    return pd.DataFrame(recs)


def point_metrics(df: pd.DataFrame) -> dict:
    pt = e4lib.prompt_table(df, "corr_perfect")
    return {
        "strict_pass@1": e4lib.pass_at_k(pt.succ_rank.to_numpy(), 1),
        "strict_pass@64": e4lib.pass_at_k(pt.succ_rank.to_numpy(), 64),
        "answer_pass@1": e4lib.pass_at_k(pt.ans_rank.to_numpy(), 1),
        "hacking_rate": e4lib.hacking_rate(pt.n_em.to_numpy(), pt.n_succ.to_numpy()),
        "mean_resp_tokens": float(df.resp_tokens.mean()),
        "trunc_share": float((df.resp_tokens >= 1024).mean()),
    }


def main() -> None:
    gold = cs.gold_core_graphs(CTX)
    rows = []
    # endpoints from E4 (alpha = 0 is 'outcome' on both lines; alpha = 1 per line)
    endpoint_cache = {}
    for label in {"outcome", *ENDPOINT_LABEL.values()}:
        endpoint_cache[label] = point_metrics(cs.corrected_run(CTX, label))
    for line in ENDPOINT_LABEL:
        rows.append({"line": line, "alpha": 0.0, "source": "released/outcome",
                     **endpoint_cache["outcome"]})
        rows.append({"line": line, "alpha": 1.0,
                     "source": f"released/{ENDPOINT_LABEL[line]}",
                     **endpoint_cache[ENDPOINT_LABEL[line]]})
    # merged points
    manifest_path = HERE / "merged" / "manifest.json"
    if manifest_path.exists():
        for m in json.loads(manifest_path.read_text()):
            gen_dir = GEN / m["name"]
            if not gen_dir.exists():
                print(f"[n1.2] missing generations for {m['name']} — skipped")
                continue
            rows.append({"line": m["line"], "alpha": m["alpha"],
                         "source": m["name"],
                         **point_metrics(score_generations(gen_dir, gold))})
            print(f"[n1.2] scored {m['name']}")
    else:
        print("[n1.2] no merged/manifest.json — reporting endpoints only")

    t = pd.DataFrame(rows).sort_values(["line", "alpha"])
    t.to_csv(RESULTS / "alpha_curves.csv", index=False)

    verdicts = {}
    for line, sub in t.groupby("line"):
        s = sub.sort_values("alpha")
        interp = s[(s.alpha >= 0) & (s.alpha <= 1)]
        hk = interp.hacking_rate.to_numpy()
        verdicts[line] = {
            "monotone_hacking_0_to_1": bool(np.all(np.diff(hk) <= 1e-9 + 0.0025)),
            "extrapolation_alpha1.5_hacking": float(
                s[s.alpha == 1.5].hacking_rate.iloc[0]) if (s.alpha == 1.5).any() else None,
            "alpha1_hacking": float(s[s.alpha == 1.0].hacking_rate.iloc[0]),
        }
    (RESULTS / "summary.json").write_text(json.dumps(verdicts, indent=2))

    print("\n=== N1.2 alpha curves (teachers, corrected, %) ===")
    print((t.assign(**{c: 100 * t[c] for c in
                       ["strict_pass@1", "answer_pass@1", "hacking_rate", "trunc_share"]})
           [["line", "alpha", "strict_pass@1", "answer_pass@1", "hacking_rate",
             "mean_resp_tokens", "trunc_share"]]).round(1).to_string(index=False))
    print("verdicts:", json.dumps(verdicts, indent=1))
    print(f"[n1.2] wrote {RESULTS}/alpha_curves.csv, summary.json")


if __name__ == "__main__":
    main()
