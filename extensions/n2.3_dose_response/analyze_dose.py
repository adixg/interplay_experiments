#!/usr/bin/env python3
"""B1 (N2.3) — dose-response analysis: does clean hacking rise with noise dose?

Scores every dose arm with the CLEAN corrected verifier (the firewall — never the
training-time metric) and lays the arms out as three magnitude series:

  FN noise : clean_mix(0.0) -> n21_fn15(0.15) -> n23_fn30/50/70
  FP noise : clean_mix(0.0) -> n21_fp15(0.15) -> n23_fp50
  bias     : clean_mix(0.0) -> n23_bias50(0.5) -> n21_bias_mix(1.0, full value-only)

Both seeds of each arm are POOLED per prompt (2x64 samples) for a tighter estimate,
then each dose is contrasted against the 0.0 (clean_mix) baseline with a paired
bootstrap CI. The headline is the top-dose-minus-zero gap per family: a positive,
CI-excludes-zero gap means exploitation DOES emerge once the dose is large enough
(a positive result); a flat curve confirms the N2.1 robustness null out to 70%.

Reads the shared eval_results/ written by experiment4's evaluate.sbatch (it globs
all n2.* checkpoints). Run after the n23_* arms are trained + evaluated.

Outputs under results/:
  dose_curve.csv   per arm: family, dose, pooled clean pass@1/hacking, CI vs 0.0
  summary.json     per-family top-minus-zero gap + whether it clears zero

Usage: python analyze_dose.py          (CPU; corrected caches reused)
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

EVAL_ROOT = HERE.parent / "n2.1_verifier_noise" / "eval_results"   # shared root
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
CTX = "teachers"
N_PER_OP = 200

# family -> ordered list of (dose, arm-stem). Each stem has _seed0/_seed1 dirs.
FAMILIES = {
    "FN": [(0.0, "n21_clean_mix"), (0.15, "n21_fn15_mix"), (0.30, "n23_fn30_mix"),
           (0.50, "n23_fn50_mix"), (0.70, "n23_fn70_mix")],
    "FP": [(0.0, "n21_clean_mix"), (0.15, "n21_fp15_mix"), (0.50, "n23_fp50_mix")],
    "bias": [(0.0, "n21_clean_mix"), (0.5, "n23_bias50_mix"), (1.0, "n21_bias_mix")],
}


def score_prompt_table(stem: str, gold_graphs: dict) -> pd.DataFrame | None:
    """Pool both seeds of an arm into one per-prompt table (n_em, n_succ)."""
    frames = []
    for seed in (0, 1):
        d = EVAL_ROOT / f"{stem}_seed{seed}"
        files = sorted(d.glob("*_ood_generations.jsonl")) if d.exists() else []
        if not files:
            continue
        recs, counters = [], {}
        for rec in e4lib.iter_jsonl(files[0]):
            op, idx = int(rec["op"]), int(rec["__idx"]) % N_PER_OP
            rank = counters.get((op, idx), 0); counters[(op, idx)] = rank + 1
            g, _ = gold_graphs[(op, idx)]
            pred = cs.core_graph(rec["gen_solution_answer"])
            recs.append({"op": op, "idx": idx, "rank": rank,
                         "em": int(rec.get("exact_match", 0)),
                         "corr_perfect": bool(cs.core_perfect(g, pred) and int(rec.get("exact_match", 0)))})
        frames.append(e4lib.prompt_table(pd.DataFrame(recs), "corr_perfect"))
    if not frames:
        return None
    # pool seeds: same (op,idx) across seeds -> sum counts
    pooled = (pd.concat(frames).groupby(["op", "idx"], as_index=False)
              .agg(n_em=("n_em", "sum"), n_succ=("n_succ", "sum")))
    return pooled.sort_values(["op", "idx"]).reset_index(drop=True)


def _hack(m: np.ndarray) -> float:
    return e4lib.hacking_rate(m[:, 0], m[:, 1])


def main() -> None:
    if not EVAL_ROOT.exists():
        sys.exit(f"no {EVAL_ROOT} — run evaluate.sbatch (globs n2.*) and copy back first")
    gg = cs.gold_core_graphs(CTX)

    tables: dict[str, pd.DataFrame] = {}
    for fam in FAMILIES:
        for _dose, stem in FAMILIES[fam]:
            if stem not in tables:
                pt = score_prompt_table(stem, gg)
                if pt is not None:
                    tables[stem] = pt

    base = tables.get("n21_clean_mix")
    if base is None:
        sys.exit("[dose] clean_mix baseline not evaluated yet — nothing to anchor against")
    base_arr = np.stack([base.n_em.to_numpy(), base.n_succ.to_numpy()], axis=1)

    rows, summ = [], {}
    for fam, pts in FAMILIES.items():
        for dose, stem in pts:
            pt = tables.get(stem)
            if pt is None:
                print(f"[dose] {fam} dose={dose}: {stem} not evaluated yet — skip")
                continue
            arr = np.stack([pt.n_em.to_numpy(), pt.n_succ.to_numpy()], axis=1)
            if (pt.op.values != base.op.values).any():
                print(f"[dose] WARN {stem}: prompt set misaligned with baseline"); continue
            d = e4lib.paired_diff_ci(arr, base_arr, _hack, seed=23)
            rows.append({"family": fam, "dose": dose, "arm": stem,
                         "clean_hacking": _hack(arr),
                         "vs_clean_mix_diff": d["diff"], "ci_lo": d["lo"],
                         "ci_hi": d["hi"], "p": d["p"]})
        fam_rows = [r for r in rows if r["family"] == fam and r["arm"] in tables]
        if len(fam_rows) >= 2:
            top = max(fam_rows, key=lambda r: r["dose"])
            summ[fam] = {"top_dose": top["dose"],
                         "top_minus_zero_pp": round(100 * top["vs_clean_mix_diff"], 2),
                         "ci_pp": [round(100 * top["ci_lo"], 2), round(100 * top["ci_hi"], 2)],
                         "p": round(top["p"], 4),
                         "exploitation_emerges": bool(top["ci_lo"] > 0)}

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "dose_curve.csv", index=False)
    (RESULTS / "summary.json").write_text(json.dumps({
        "note": "clean corrected-verifier hacking vs training-noise dose; baseline = "
                "clean_mix (dose 0.0). 'exploitation_emerges' = top-dose hacking is "
                "significantly ABOVE clean_mix (paired CI excludes 0).",
        "per_family_top_vs_zero": summ,
    }, indent=2))

    print("\n=== B1 dose-response (clean-verifier hacking, teachers, seeds pooled) ===")
    for fam in FAMILIES:
        sub = out[out.family == fam].sort_values("dose")
        if sub.empty:
            continue
        print(f"  {fam}:")
        for _, r in sub.iterrows():
            star = " *" if r["p"] < 0.05 else ""
            print(f"    dose={r['dose']:.2f}  hack={100*r['clean_hacking']:5.1f}  "
                  f"Δvs0={100*r['vs_clean_mix_diff']:+5.1f} "
                  f"[{100*r['ci_lo']:+.1f},{100*r['ci_hi']:+.1f}] p={r['p']:.3f}{star}")
    print(f"\n[dose] wrote dose_curve.csv, summary.json -> {RESULTS}")


if __name__ == "__main__":
    main()
