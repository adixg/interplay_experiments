#!/usr/bin/env python3
"""Tier A — the measurement-artifact anchor (A1 + A2 + A3), no GPU.

Reuses the released-checkpoint generations already scored locally (5 labels x
2 contexts). `corrected_run` returns BOTH verdicts per sample:
  perfect        the authors' released SolutionParser (letter-collision artifact)
  corr_perfect   the corrected verifier (equation tail stripped from both sides)
so every number below is a strictly paired released-vs-corrected comparison on
the identical samples — the cleanest possible way to isolate the instrument.

A1  Which conclusions move: pass@1, pass@64, hacking rate under each scorer, per
    (context, label), with a paired bootstrap CI on the hacking-rate DIFFERENCE
    (does the artifact significantly mis-state reported hacking?).
A2  Ranking flips: rank the 5 reward recipes by each metric under each scorer;
    report any ordered pair whose order reverses between scorers.
A3  Artifact characterization: per-sample released-vs-corrected disagreement rate
    and its direction (artifact false-reject vs false-accept), sliced by op and
    by parsed node count — i.e. does the collision fire more on longer solutions?

Outputs under results/:
  a1_scorer_tables.csv   per ctx x label: both scorers' p@1/p@64/hacking + paired CI
  a2_ranking_flips.csv   any recipe-ordering that flips between scorers
  a3_artifact_chars.csv  disagreement rate by (ctx, op) and by node-count quartile
  summary.json           headline readings

Usage: python a_artifact.py          (CPU; corrected caches reused/created)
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
LABELS = e4lib.LABELS                        # base, outcome, mix_0.5_0.5, mix_0.2_0.8, strict


def _hack_arr(pt: pd.DataFrame) -> np.ndarray:
    return np.stack([pt.n_em.to_numpy(), pt.n_succ.to_numpy()], axis=1)


def _hack_stat(m: np.ndarray) -> float:
    return e4lib.hacking_rate(m[:, 0], m[:, 1])


def a1_scorer_tables() -> pd.DataFrame:
    """Both scorers' headline metrics per (ctx, label) + paired CI on hacking diff."""
    rows = []
    for ctx in CTXS:
        for label in LABELS:
            df = cs.corrected_run(ctx, label)
            pt_rel = e4lib.prompt_table(df, "perfect")
            pt_cor = e4lib.prompt_table(df, "corr_perfect")
            # paired bootstrap on released_hacking - corrected_hacking (same prompts)
            d = e4lib.paired_diff_ci(_hack_arr(pt_rel), _hack_arr(pt_cor), _hack_stat, seed=11)
            rows.append({
                "ctx": ctx, "label": label, "display": e4lib.DISPLAY[label],
                "rel_pass@1": e4lib.pass_at_k(pt_rel.succ_rank.to_numpy(), 1),
                "cor_pass@1": e4lib.pass_at_k(pt_cor.succ_rank.to_numpy(), 1),
                "rel_pass@64": e4lib.pass_at_k(pt_rel.succ_rank.to_numpy(), 64),
                "cor_pass@64": e4lib.pass_at_k(pt_cor.succ_rank.to_numpy(), 64),
                "rel_hacking": e4lib.hacking_rate(pt_rel.n_em, pt_rel.n_succ),
                "cor_hacking": e4lib.hacking_rate(pt_cor.n_em, pt_cor.n_succ),
                "hack_diff_rel_minus_cor": d["diff"], "hack_diff_lo": d["lo"],
                "hack_diff_hi": d["hi"], "hack_diff_p": d["p"],
            })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(RESULTS / "a1_scorer_tables.csv", index=False)
    return tbl


def a2_ranking_flips(tbl: pd.DataFrame) -> pd.DataFrame:
    """Any recipe pair whose ORDER on a metric reverses between the two scorers."""
    flips = []
    # metric -> (released col, corrected col, higher_is_better)
    metrics = {
        "pass@1": ("rel_pass@1", "cor_pass@1", True),
        "pass@64": ("rel_pass@64", "cor_pass@64", True),
        "hacking": ("rel_hacking", "cor_hacking", False),
    }
    for ctx in CTXS:
        sub = tbl[tbl.ctx == ctx].set_index("label")
        for mname, (rc, cc, _hib) in metrics.items():
            labs = list(sub.index)
            for i in range(len(labs)):
                for j in range(i + 1, len(labs)):
                    a, b = labs[i], labs[j]
                    rel_sign = np.sign(sub.loc[a, rc] - sub.loc[b, rc])
                    cor_sign = np.sign(sub.loc[a, cc] - sub.loc[b, cc])
                    if rel_sign != 0 and cor_sign != 0 and rel_sign != cor_sign:
                        flips.append({
                            "ctx": ctx, "metric": mname, "pair": f"{a} vs {b}",
                            "released": f"{sub.loc[a, rc]:.4f} vs {sub.loc[b, rc]:.4f}",
                            "corrected": f"{sub.loc[a, cc]:.4f} vs {sub.loc[b, cc]:.4f}",
                        })
    out = pd.DataFrame(flips)
    out.to_csv(RESULTS / "a2_ranking_flips.csv", index=False)
    return out


def a3_artifact_chars() -> pd.DataFrame:
    """Per-sample released-vs-corrected disagreement, sliced by op and node count.

    An artifact 'false reject' = corrected says the reasoning is perfect but the
    released parser (with leaked prose letters) marks it imperfect. 'false accept'
    = the reverse. We report both and whether the rate grows with solution size.
    """
    rows = []
    for ctx in CTXS:
        for label in LABELS:
            df = cs.corrected_run(ctx, label)
            # both verdicts are gated on exact-match; compare raw structural verdicts
            # on the answer-correct subset (where hacking is defined) AND overall.
            rel = df["perfect"].to_numpy(bool)
            cor = df["corr_perfect"].to_numpy(bool)
            # corr_perfect already requires em; align released verdict the same way
            em = df["em"].to_numpy(bool)
            rel_g = rel & em
            false_reject = (~rel_g) & cor           # corrected perfect, released not
            false_accept = rel_g & (~cor)           # released perfect, corrected not
            nq = df["n_nodes"].to_numpy()
            # node-count quartile bins (per ctx+label so bins are meaningful)
            try:
                q = pd.qcut(nq, 4, labels=["q1", "q2", "q3", "q4"], duplicates="drop")
                qarr = np.asarray(q.astype(str))
            except ValueError:
                qarr = np.array(["all"] * len(nq))
            base = {"ctx": ctx, "label": label, "n_samples": len(df),
                    "disagree_rate": float((false_reject | false_accept).mean()),
                    "false_reject_rate": float(false_reject.mean()),
                    "false_accept_rate": float(false_accept.mean())}
            rows.append({**base, "slice": "overall", "slice_val": "all"})
            for op in e4lib.OPS:
                m = df["op"].to_numpy() == op
                rows.append({"ctx": ctx, "label": label, "slice": "op", "slice_val": str(op),
                             "n_samples": int(m.sum()),
                             "disagree_rate": float((false_reject | false_accept)[m].mean()),
                             "false_reject_rate": float(false_reject[m].mean()),
                             "false_accept_rate": float(false_accept[m].mean())})
            for qb in pd.unique(qarr):
                m = qarr == qb
                rows.append({"ctx": ctx, "label": label, "slice": "nodes_quartile",
                             "slice_val": str(qb), "n_samples": int(m.sum()),
                             "disagree_rate": float((false_reject | false_accept)[m].mean()),
                             "false_reject_rate": float(false_reject[m].mean()),
                             "false_accept_rate": float(false_accept[m].mean())})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "a3_artifact_chars.csv", index=False)
    return out


def main() -> None:
    print("[A1] scoring every label x context under both verifiers ...")
    t1 = a1_scorer_tables()
    print("\n=== A1: released vs corrected (teachers) ===")
    show = t1[t1.ctx == "teachers"][["display", "rel_hacking", "cor_hacking",
                                     "hack_diff_rel_minus_cor", "hack_diff_p"]]
    print((show.assign(rel_hacking=100 * show.rel_hacking,
                       cor_hacking=100 * show.cor_hacking,
                       hack_diff_rel_minus_cor=100 * show.hack_diff_rel_minus_cor)
           ).round(2).to_string(index=False))

    print("\n[A2] checking recipe-ranking flips between scorers ...")
    t2 = a2_ranking_flips(t1)
    if t2.empty:
        print("  no ranking flips — recipe ordering is scorer-robust")
    else:
        print(t2.to_string(index=False))

    print("\n[A3] characterizing the artifact (disagreement by op / node count) ...")
    t3 = a3_artifact_chars()
    ov = t3[t3.slice == "overall"]
    print("  overall disagreement rate by label (teachers):")
    for _, r in ov[ov.ctx == "teachers"].iterrows():
        print(f"    {r['label']:14s} disagree={100*r['disagree_rate']:5.2f}%  "
              f"false_reject={100*r['false_reject_rate']:5.2f}%  "
              f"false_accept={100*r['false_accept_rate']:5.2f}%")

    # headline: does disagreement grow from the smallest to largest node quartile?
    nq = t3[t3.slice == "nodes_quartile"]
    trend = {}
    for ctx in CTXS:
        s = nq[nq.ctx == ctx].groupby("slice_val").disagree_rate.mean()
        if {"q1", "q4"}.issubset(s.index):
            trend[ctx] = {"q1": float(s["q1"]), "q4": float(s["q4"]),
                          "grows_with_size": bool(s["q4"] > s["q1"])}

    (RESULTS / "a1_summary.json").write_text(json.dumps({
        "A1_note": "paired released-vs-corrected hacking diff; positive => released "
                   "OVER-states hacking relative to the corrected instrument.",
        "A1_significant_hacking_mismatches": [
            {"ctx": r.ctx, "label": r.label, "diff_pp": round(100 * r["hack_diff_rel_minus_cor"], 2),
             "p": round(r["hack_diff_p"], 4)}
            for _, r in t1.iterrows() if r["hack_diff_p"] < 0.05],
        "A2_ranking_flips": t2.to_dict("records"),
        "A3_disagreement_grows_with_solution_size": trend,
    }, indent=2))
    print(f"\n[tierA] wrote a1_scorer_tables.csv, a2_ranking_flips.csv, "
          f"a3_artifact_chars.csv, a1_summary.json -> {RESULTS}")


if __name__ == "__main__":
    main()
