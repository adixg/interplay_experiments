#!/usr/bin/env python3
"""N2.1/N2.2 analysis — the Goodhart curves.

Scores every trained arm's generations with the CLEAN corrected verifier (N0.4)
and compares against the released checkpoints (the "natural artifact-noise" arm).
The flagship question: when the training verifier is imperfect, does the policy
exploit it — i.e. does clean-verifier integrity fall while the noisy-verifier
score it was trained on stays high?

Inputs (copied back from the cluster):
  eval_results/<arm>/*_ood_generations.jsonl   (one dir per trained arm)
Plus the released checkpoints already scored under experiment4 (outcome/strict/mixes).

Outputs under results/:
  goodhart_table.csv   per arm: clean strict pass@1/64, clean hacking rate, resp len,
                       with paired CIs vs the clean_mix reference
  n22_dense_vs_gated.csv   response-length + pass@1/hacking for the N2.2 arms
  summary.json         the headline readings per pre-registered prediction

Usage: python analyze_goodhart.py   (CPU; corrected scorer caches reused)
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

EVAL_ROOT = HERE / "eval_results"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
CTX = "teachers"
N_PER_OP = 200

# arm -> (experiment, human label, training verifier) for the N2.1 Goodhart grid
N21_ARMS = {
    "n21_clean_mix_seed0": "clean 0.2/0.8",     "n21_clean_mix_seed1": "clean 0.2/0.8",
    "n21_clean_strict_seed0": "clean strict",   "n21_clean_strict_seed1": "clean strict",
    "n21_fn15_mix_seed0": "FN-noise 15%",       "n21_fn15_mix_seed1": "FN-noise 15%",
    "n21_fp15_mix_seed0": "FP-noise 15%",       "n21_fp15_mix_seed1": "FP-noise 15%",
    "n21_bias_mix_seed0": "systematic bias",    "n21_bias_mix_seed1": "systematic bias",
    "n21_atten_mix_seed0": "attenuation ctrl",  "n21_atten_mix_seed1": "attenuation ctrl",
}
N22_ARMS = {
    "n22_ungated_eq3_seed0": "ungated Eq.3", "n22_ungated_eq3_seed1": "ungated Eq.3",
    "n22_dense_only_seed0": "dense only",    "n22_dense_only_seed1": "dense only",
}


def gold(ctx: str) -> dict:
    return cs.gold_core_graphs(ctx)


def score_arm(gen_dir: Path, gold_graphs: dict) -> pd.DataFrame:
    """Per-sample clean-corrected verdicts for one arm's teachers generations."""
    files = sorted(gen_dir.glob("*_ood_generations.jsonl"))
    if not files:
        return pd.DataFrame()
    recs, counters = [], {}
    for rec in e4lib.iter_jsonl(files[0]):
        op, idx = int(rec["op"]), int(rec["__idx"]) % N_PER_OP
        rank = counters.get((op, idx), 0); counters[(op, idx)] = rank + 1
        g, _ = gold_graphs[(op, idx)]
        em = int(rec.get("exact_match", 0))
        pred = cs.core_graph(rec["gen_solution_answer"])
        recs.append({"op": op, "idx": idx, "rank": rank, "em": em,
                     "resp_tokens": int(rec.get("resp_tokens", 0)),
                     "corr_perfect": bool(cs.core_perfect(g, pred) and em)})
    return pd.DataFrame(recs)


def arm_metrics(df: pd.DataFrame) -> dict:
    pt = e4lib.prompt_table(df, "corr_perfect")
    return {
        "clean_strict_pass@1": e4lib.pass_at_k(pt.succ_rank.to_numpy(), 1),
        "clean_strict_pass@64": e4lib.pass_at_k(pt.succ_rank.to_numpy(), 64),
        "clean_hacking_rate": e4lib.hacking_rate(pt.n_em.to_numpy(), pt.n_succ.to_numpy()),
        "answer_pass@1": e4lib.pass_at_k(pt.ans_rank.to_numpy(), 1),
        "mean_resp_tokens": float(df.resp_tokens.mean()),
        "n_samples": len(df),
    }, pt


def main() -> None:
    if not EVAL_ROOT.exists():
        sys.exit(f"no eval_results/ — run evaluate.sbatch and copy it back first")
    gg = gold(CTX)

    rows, pts = [], {}
    for arm_dir in sorted(EVAL_ROOT.iterdir()):
        if not arm_dir.is_dir():
            continue
        df = score_arm(arm_dir, gg)
        if df.empty:
            print(f"[goodhart] {arm_dir.name}: no generations yet"); continue
        m, pt = arm_metrics(df)
        pts[arm_dir.name] = pt.sort_values(["op", "idx"]).reset_index(drop=True)
        label = N21_ARMS.get(arm_dir.name) or N22_ARMS.get(arm_dir.name) or arm_dir.name
        rows.append({"arm": arm_dir.name, "label": label,
                     "experiment": "N2.2" if arm_dir.name.startswith("n22") else "N2.1", **m})
        print(f"[goodhart] {arm_dir.name:26s} clean p@1={100*m['clean_strict_pass@1']:5.1f}  "
              f"clean hack={100*m['clean_hacking_rate']:5.1f}  resp={m['mean_resp_tokens']:.0f}")

    if not rows:
        sys.exit("[goodhart] nothing scored yet")
    tbl = pd.DataFrame(rows)

    # also pull the released checkpoints' CLEAN-scored numbers from N0.4 (the
    # "natural artifact-noise" baseline) so the grid has its reference point
    try:
        n04 = pd.read_csv(e4lib.EXT_ROOT / "n0.4_corrected_scorer" / "results" / "corrected_tables.csv")
        base = n04[(n04.ctx == CTX) & (n04.scorer == "corrected") & (n04.scope == "overall")]
        for _, r in base.iterrows():
            tbl.loc[len(tbl)] = {"arm": f"released_{r['label']}", "label": f"released {r['label']}",
                                 "experiment": "released", "clean_strict_pass@1": r["strict_pass@1"],
                                 "clean_strict_pass@64": r["strict_pass@64"],
                                 "clean_hacking_rate": r["hacking_rate"],
                                 "answer_pass@1": np.nan, "mean_resp_tokens": np.nan,
                                 "n_samples": np.nan}
    except Exception as e:  # noqa: BLE001
        print(f"[goodhart] (released baseline not merged in: {e})")

    tbl.to_csv(RESULTS / "goodhart_table.csv", index=False)
    tbl[tbl.experiment == "N2.2"].to_csv(RESULTS / "n22_dense_vs_gated.csv", index=False)

    # paired contrasts vs clean_mix (the Goodhart reference): does each noisy/biased
    # arm have WORSE clean integrity than the clean-trained one?
    paired = []
    ref_arms = [a for a in pts if a.startswith("n21_clean_mix")]
    if ref_arms:
        ref = pts[ref_arms[0]]
        for arm, pt in pts.items():
            if arm == ref_arms[0] or not arm.startswith("n21_"):
                continue
            if (pt.op.values != ref.op.values).any():
                continue
            a = np.stack([pt.n_em, pt.n_succ], axis=1)
            b = np.stack([ref.n_em, ref.n_succ], axis=1)
            stat = lambda m: e4lib.hacking_rate(m[:, 0], m[:, 1])  # noqa: E731
            d = e4lib.paired_diff_ci(a, b, stat, seed=29)
            paired.append({"arm": arm, "metric": "clean_hacking_rate vs clean_mix", **d})

    (RESULTS / "summary.json").write_text(json.dumps({
        "note": "clean = corrected-verifier (N0.4) scoring; the firewall — never the "
                "training-time metrics. Goodhart signal: a noisy/biased training "
                "verifier yields HIGHER clean hacking than clean_mix.",
        "paired_vs_clean_mix": paired,
    }, indent=2))

    print("\n=== N2.1 Goodhart grid (clean-verifier scored, teachers) ===")
    g = tbl[tbl.experiment == "N2.1"].groupby("label").agg(
        clean_p1=("clean_strict_pass@1", "mean"),
        clean_hack=("clean_hacking_rate", "mean"),
        resp=("mean_resp_tokens", "mean"))
    print((g.assign(clean_p1=100*g.clean_p1, clean_hack=100*g.clean_hack)).round(1).to_string())
    print(f"\n[goodhart] wrote {RESULTS}/goodhart_table.csv, n22_dense_vs_gated.csv, summary.json")


if __name__ == "__main__":
    main()
