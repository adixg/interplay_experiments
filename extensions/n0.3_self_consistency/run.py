#!/usr/bin/env python3
"""N0.3 — The self-consistency dividend of process rewards.

Hypothesis: process-trained models are right for consistent reasons, so majority
voting gains more (and verifier-certified voting even more) than for outcome-trained
models; mechanistically, their WRONG answers should be more scattered (higher
wrong-answer entropy), which is what makes voting work.

Design notes (from the red-team review):
  - answers normalized numerically (fractions, thousands commas) and binned at
    round(x, 9); unparseable/empty answers abstain; all-abstain prompts count wrong;
    ties broken by the plurality answer whose first occurrence is earliest.
  - the raw vote@k dividend has a ceiling confound (shrinks as pass@1 rises), so the
    headline mechanistic statistic is per-prompt WRONG-ANSWER ENTROPY (normalized),
    which is ceiling-free; vote@k tables are reported alongside.
  - verifier-certified voting (vote restricted to corrected-strict-verified samples)
    uses the N0.4 instrument and upper-bounds test-time verification gains.

Outputs: results/vote_tables.csv, results/entropy.csv, results/summary.json
Run: python run.py (CPU, ~3 min warm)
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "common"))
import e4lib  # noqa: E402
import corrected_scorer as cs  # noqa: E402

RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
KS = [1, 4, 16, 64]


def norm_answer(raw) -> str | None:
    """Normalized vote key; None = abstain."""
    v = e4lib.parse_numeric(raw)
    if v is not None:
        return f"num:{round(v, 9)}"
    s = str(raw).strip().rstrip(".").strip() if raw is not None else ""
    return f"str:{s}" if s else None


def majority(keys: list[str | None]) -> str | None:
    """Plurality with earliest-first-occurrence tie-break; abstains excluded."""
    votes = [k for k in keys if k is not None]
    if not votes:
        return None
    counts = Counter(votes)
    best = max(counts.values())
    for k in votes:                       # earliest first occurrence among tied
        if counts[k] == best:
            return k
    return None


def wrong_entropy(keys: list[str | None], gold_key: str) -> float | None:
    wrong = [k for k in keys if k is not None and k != gold_key]
    if len(wrong) < 2:
        return None
    counts = np.array(list(Counter(wrong).values()), dtype=float)
    p = counts / counts.sum()
    h = -(p * np.log2(p)).sum()
    hmax = math.log2(len(wrong))
    return float(h / hmax) if hmax > 0 else 0.0


def analyze_run(ctx: str, label: str) -> pd.DataFrame:
    df = cs.corrected_run(ctx, label)   # brings corr_perfect + text columns
    recs = []
    for (op, idx), sub in df.groupby(["op", "idx"], sort=True):
        sub = sub.sort_values("rank")
        keys = [norm_answer(a) for a in sub["gen_answer"]]
        gold_key = norm_answer(sub["gold_answer"].iloc[0])
        em = sub["em"].to_numpy()
        cert = sub["corr_perfect"].to_numpy()
        rec = {"op": op, "idx": idx,
               "pass1": int(em[0]),
               "entropy_wrong": wrong_entropy(keys, gold_key),
               "n_abstain": sum(k is None for k in keys)}
        for k in KS:
            rec[f"vote@{k}"] = int(majority(keys[:k]) == gold_key)
        # verifier-certified vote: among certified samples only (fallback: plain vote)
        cert_keys = [k for k, c in zip(keys, cert) if c]
        rec["cert_vote@64"] = int((majority(cert_keys) if cert_keys
                                   else majority(keys)) == gold_key)
        rec["n_certified"] = int(cert.sum())
        recs.append(rec)
    out = pd.DataFrame(recs)
    out["ctx"], out["label"] = ctx, label
    return out


def main() -> None:
    per_prompt = {}
    rows, ent_rows = [], []
    for ctx in e4lib.CONTEXTS:
        for label in e4lib.LABELS:
            pp = analyze_run(ctx, label)
            per_prompt[(ctx, label)] = pp.sort_values(["op", "idx"]).reset_index(drop=True)
            for scope, sub in [("overall", pp)] + [
                    (b, pp[pp.op.isin(ops)]) for b, ops in e4lib.BANDS.items()]:
                row = {"ctx": ctx, "label": label, "scope": scope,
                       "pass@1": sub["pass1"].mean(),
                       "cert_vote@64": sub["cert_vote@64"].mean(),
                       "dividend_vote64": (sub["vote@64"] - sub["pass1"]).mean(),
                       "abstain_share": sub["n_abstain"].sum() / (64 * len(sub)),
                       "mean_wrong_entropy": sub["entropy_wrong"].dropna().mean(),
                       "n_prompts": len(sub)}
                for k in KS:
                    row[f"vote@{k}"] = sub[f"vote@{k}"].mean()
                rows.append(row)
            print(f"[n0.3] {ctx}/{label} done")

    tables = pd.DataFrame(rows)
    tables.to_csv(RESULTS / "vote_tables.csv", index=False)

    # paired contrasts vs outcome: vote dividend and wrong-answer entropy
    paired = []
    for ctx in e4lib.CONTEXTS:
        base = per_prompt[(ctx, "outcome")]
        for label in ("mix_0.5_0.5", "mix_0.2_0.8", "strict", "base"):
            other = per_prompt[(ctx, label)]
            assert (base.op.values == other.op.values).all()
            d_div = e4lib.paired_diff_ci(
                (other["vote@64"] - other["pass1"]).to_numpy(float),
                (base["vote@64"] - base["pass1"]).to_numpy(float),
                np.mean, seed=11)
            mask = base["entropy_wrong"].notna() & other["entropy_wrong"].notna()
            d_ent = e4lib.paired_diff_ci(
                other.loc[mask, "entropy_wrong"].to_numpy(float),
                base.loc[mask, "entropy_wrong"].to_numpy(float),
                np.mean, seed=11)
            paired.append({"ctx": ctx, "comparison": f"{label} - outcome",
                           "vote64_dividend_diff": d_div,
                           "wrong_entropy_diff": d_ent})
    (RESULTS / "summary.json").write_text(json.dumps(
        {"paired_vs_outcome": paired}, indent=2))

    print("\n=== N0.3 overall (answer-level) ===")
    ov = tables[tables.scope == "overall"].set_index(["ctx", "label"])
    print((100 * ov[["pass@1", "vote@64", "cert_vote@64", "dividend_vote64",
                     "mean_wrong_entropy"]]).round(1).to_string())
    print(f"[n0.3] wrote {RESULTS}/vote_tables.csv, summary.json")


if __name__ == "__main__":
    main()
