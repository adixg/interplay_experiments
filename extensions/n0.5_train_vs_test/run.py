#!/usr/bin/env python3
"""N0.5 — Train-time process reward vs test-time process verification, at matched
sample budget.

Question (the one reviewers ask first): is training with a process reward just
amortized test-time verification? With every sample already verifier-scored
(corrected instrument from N0.4), we can simulate verifier-certified best-of-n for
the OUTCOME-trained model and ask at what budget n it matches the process-trained
models' single-sample behavior.

Estimators (unbiased subset form, per prompt with c certified among N=64):
  P(>=1 certified in n draws) = 1 - C(N-c, n) / C(N, n)
  certified@n  := that probability (a certified sample is both answer-correct and
                  process-valid by construction)
  answer@n     := certified@n + (1 - certified@n) * p_fallback, where p_fallback is
                  the answer-accuracy among NON-certified samples of that prompt
                  (the selector returns an uncertified sample when none certify)
  E[draws]     := expected draws to first certification under sequential sampling,
                  capped at n (reported at n=64)

Headline: the exchange rate n* = smallest n where outcome-model certified@n >= the
strict/mix models' certified@1, per context (and per band).

Outputs: results/curves.csv, results/exchange_rates.json
Run: python run.py (CPU, ~2 min warm)
"""

from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "common"))
import e4lib  # noqa: E402
import corrected_scorer as cs  # noqa: E402

RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
N = 64
BUDGETS = [1, 2, 4, 8, 16, 32, 64]


def p_hit(c: int, n: int) -> float:
    """P(at least one of c certified in an n-subset of N)."""
    if c == 0:
        return 0.0
    if n + c > N:
        return 1.0
    return 1.0 - comb(N - c, n) / comb(N, n)


def per_prompt_stats(df: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for (op, idx), sub in df.groupby(["op", "idx"], sort=True):
        c = int(sub["corr_perfect"].sum())
        noncert = sub[~sub["corr_perfect"]]
        p_fb = float(noncert["em"].mean()) if len(noncert) else 1.0
        recs.append({"op": op, "idx": idx, "c": c, "p_fallback": p_fb,
                     "em1": int(sub.sort_values("rank")["em"].iloc[0]),
                     "cert1": c / N})
    return pd.DataFrame(recs)


def curves_for(pt: pd.DataFrame) -> dict:
    out = {}
    for n in BUDGETS:
        ph = pt["c"].apply(lambda c: p_hit(int(c), n)).to_numpy()
        out[f"certified@{n}"] = float(ph.mean())
        out[f"answer@{n}"] = float((ph + (1 - ph) * pt["p_fallback"]).mean())
    return out


def main() -> None:
    rows, exchange = [], {}
    stats = {}
    for ctx in e4lib.CONTEXTS:
        for label in e4lib.LABELS:
            df = cs.corrected_run(ctx, label)
            stats[(ctx, label)] = per_prompt_stats(df)

    for ctx in e4lib.CONTEXTS:
        for label in e4lib.LABELS:
            pt = stats[(ctx, label)]
            for scope, sub in [("overall", pt)] + [
                    (b, pt[pt.op.isin(ops)]) for b, ops in e4lib.BANDS.items()]:
                rows.append({"ctx": ctx, "label": label, "scope": scope,
                             **curves_for(sub), "n_prompts": len(sub)})
        # exchange rates: outcome + verifier@n vs process models' certified@1
        out_pt = stats[(ctx, "outcome")]
        for target_label in ("mix_0.5_0.5", "mix_0.2_0.8", "strict"):
            tgt = stats[(ctx, target_label)]
            per_scope = {}
            for scope, sub_o, sub_t in [("overall", out_pt, tgt)] + [
                    (b, out_pt[out_pt.op.isin(ops)], tgt[tgt.op.isin(ops)])
                    for b, ops in e4lib.BANDS.items()]:
                target = float(np.mean(sub_t["cert1"]))  # certified@1 == E[c]/N
                n_star = None
                for n in range(1, N + 1):
                    val = float(np.mean([p_hit(int(c), n) for c in sub_o["c"]]))
                    if val >= target:
                        n_star = n
                        break
                per_scope[scope] = {"target_certified@1": target, "n_star": n_star}
            exchange[f"{ctx}: outcome+verifier vs {target_label}"] = per_scope

    pd.DataFrame(rows).to_csv(RESULTS / "curves.csv", index=False)
    (RESULTS / "exchange_rates.json").write_text(json.dumps(exchange, indent=2))

    print("=== N0.5 certified-accuracy curves (overall, %) ===")
    t = pd.DataFrame(rows)
    ov = t[t.scope == "overall"].set_index(["ctx", "label"])
    print((100 * ov[[f"certified@{n}" for n in (1, 2, 4, 16, 64)]]).round(1).to_string())
    print("\n=== exchange rates (n* samples of outcome+verifier to match certified@1) ===")
    for k, v in exchange.items():
        print(f"  {k}: " + ", ".join(f"{s}: n*={d['n_star']}" for s, d in v.items()))
    print(f"[n0.5] wrote {RESULTS}/curves.csv, exchange_rates.json")


if __name__ == "__main__":
    main()
