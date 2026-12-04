#!/usr/bin/env python3
"""N0.4 — Corrected scorer ("verifier v2"): validation gates + full re-scoring.

Gates (hard failures if violated):
  A. Corrected gold self-scoring: every gold solution scores perfect against its
     own corrected core graph (both contexts, all ops).
  B. Audit regression: corrected metrics on the 6 runs x ops{12,20} audited in
     experiment4/analysis/validation/corrected_metrics.json reproduce within 1.5pp.
Demonstration (the artifact, quantified):
  C. Relettering test: consistently renaming the single-letter variable symbols in
     gold solutions (a semantics-preserving change) breaks the ORIGINAL scorer but
     not the corrected one.
Deliverable:
  D. Corrected headline tables for all 10 runs (orig vs corrected strict pass@1/64
     and hacking rate, overall + per band) -> results/corrected_tables.csv,
     results/summary.json; paired corrected hacking ladder CIs.

Run:  python run.py   (CPU only; ~2 min with warm caches, ~10 min cold)
"""

from __future__ import annotations

import json
import re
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
AUDIT_JSON = e4lib.E4_ROOT / "analysis" / "validation" / "corrected_metrics.json"

LETTER_POOL = [c for c in "QWRTYUOPSDFGHJKLZXCVBNM" if c not in "AI"] \
            + [c for c in "qwrtyuopsdfghjklzxcvbnm" if c not in "ai"]
DEF_RE = re.compile(r"\bas ([A-Za-z])\b")


# --------------------------------------------------------------- Gate A
def gate_a_gold_self_scoring() -> dict:
    out = {}
    for ctx in e4lib.CONTEXTS:
        gold = cs.gold_core_graphs(ctx)
        bad = []
        for (op, idx), (g, _topo) in gold.items():
            pred = cs.core_graph(e4lib.load_val_rows(ctx, op)[idx]["solution"])
            if not cs.core_perfect(g, pred):
                bad.append((op, idx))
        out[ctx] = {"n": len(gold), "failures": bad}
        assert not bad, f"GATE A FAILED ({ctx}): corrected gold self-scoring failures: {bad[:5]}"
    print(f"[gate A] PASS — corrected gold self-scoring 100% ({ {c: v['n'] for c, v in out.items()} })")
    return out


# --------------------------------------------------------------- Gate C (demonstration)
def reletter(solution: str, seed: int) -> str | None:
    """Consistently remap the solution's single-letter variable symbols to fresh
    letters (semantics-preserving). Returns None if no safe mapping exists."""
    defined = []
    for m in DEF_RE.finditer(solution):
        ch = m.group(1)
        if ch not in defined:
            defined.append(ch)
    if not defined:
        return None
    rng = np.random.default_rng(seed)
    pool = [c for c in LETTER_POOL if c not in defined
            and not re.search(rf"\b{re.escape(c)}\b", solution)]
    if len(pool) < len(defined):
        return None
    rng.shuffle(pool)
    mapping = dict(zip(defined, pool))
    # two-phase replace to avoid collisions
    tmp = solution
    for i, (src, _dst) in enumerate(mapping.items()):
        tmp = re.sub(rf"\b{re.escape(src)}\b", f"\x00{i}\x00", tmp)
    for i, (_src, dst) in enumerate(mapping.items()):
        tmp = tmp.replace(f"\x00{i}\x00", dst)
    return tmp


def original_perfect(gold_solution: str, pred_solution: str) -> bool:
    """Replicate the authors' full-pipeline verdict (no tail strip)."""
    try:
        gold_g = cs._parser.build_graph(cs._parser.parse(gold_solution))
        pred_g = cs._parser.build_graph(cs._parser.parse(pred_solution))
    except Exception:
        return False
    rep = gold_g.compare(pred_g, value_tolerance=1e-6)
    return not (rep["value_mismatches"] or rep["dependency_mismatches"]
                or rep["missing_in_pred"] or rep["answer_mismatch"] is not None)


def gate_c_relettering(n_per_cell: int = 50) -> dict:
    res = {}
    for ctx in e4lib.CONTEXTS:
        gold = cs.gold_core_graphs(ctx)
        n = orig_ok = corr_ok = 0
        for op in e4lib.OPS:
            rows = e4lib.load_val_rows(ctx, op)
            for idx in range(min(n_per_cell, len(rows))):
                sol = rows[idx]["solution"]
                rl = reletter(sol, seed=op * 1000 + idx)
                if rl is None:
                    continue
                n += 1
                orig_ok += original_perfect(sol, rl)
                corr_ok += cs.core_perfect(gold[(op, idx)][0], cs.core_graph(rl))
        res[ctx] = {"n": n, "original_perfect_rate": orig_ok / n,
                    "corrected_perfect_rate": corr_ok / n}
        print(f"[gate C] {ctx}: relettered gold scored perfect — "
              f"original {100*orig_ok/n:.1f}% vs corrected {100*corr_ok/n:.1f}% (n={n})")
        assert corr_ok / n >= 0.99, f"GATE C FAILED: corrected scorer broke on relettering ({ctx})"
    return res


# --------------------------------------------------------------- Gate B + tables
def band_of(op: int) -> str:
    return "edge" if op in e4lib.BANDS["edge"] else "hard"


def run_tables() -> tuple[pd.DataFrame, dict]:
    rows, paired_store = [], {}
    for ctx in e4lib.CONTEXTS:
        for label in e4lib.LABELS:
            df = cs.corrected_run(ctx, label)
            for scorer, col in (("original", "perfect"), ("corrected", "corr_perfect")):
                pt = e4lib.prompt_table(df, col)
                paired_store[(ctx, label, scorer)] = pt.sort_values(["op", "idx"]).reset_index(drop=True)
                for scope, sub in [("overall", pt)] + [
                        (b, pt[pt.op.isin(ops)]) for b, ops in e4lib.BANDS.items()]:
                    rows.append({
                        "ctx": ctx, "label": label, "scorer": scorer, "scope": scope,
                        "strict_pass@1": e4lib.pass_at_k(sub.succ_rank.to_numpy(), 1),
                        "strict_pass@64": e4lib.pass_at_k(sub.succ_rank.to_numpy(), 64),
                        "hacking_rate": e4lib.hacking_rate(sub.n_em.to_numpy(),
                                                           sub.n_succ.to_numpy()),
                        "n_prompts": len(sub),
                    })
            print(f"[rescore] {ctx}/{label} done")
    return pd.DataFrame(rows), paired_store


def gate_b_audit_regression(tables: pd.DataFrame) -> None:
    if not AUDIT_JSON.exists():
        print("[gate B] SKIP — audit corrected_metrics.json not found")
        return
    audit = {r["run"]: r for r in json.loads(AUDIT_JSON.read_text())}
    checked = 0
    for run, a in audit.items():
        ctx, label = run.split("/")
        # audit covered ops {12,20} only -> recompute our corrected stats on that subset
        df = cs.corrected_run(ctx, label)
        pt = e4lib.prompt_table(df[df.op.isin([12, 20])], "corr_perfect")
        p1 = e4lib.pass_at_k(pt.succ_rank.to_numpy(), 1)
        hk = e4lib.hacking_rate(pt.n_em.to_numpy(), pt.n_succ.to_numpy())
        d1 = abs(p1 - a["strict_p1_corr"])
        d2 = abs(hk - a["hack_rate_corr"])
        assert d1 <= 0.015 and d2 <= 0.015, \
            f"GATE B FAILED {run}: p1 {p1:.3f} vs audit {a['strict_p1_corr']:.3f}, " \
            f"hack {hk:.3f} vs {a['hack_rate_corr']:.3f}"
        checked += 1
    print(f"[gate B] PASS — reproduced the audit's corrected metrics on {checked} runs (|Δ|≤1.5pp)")


def paired_ladder(paired_store: dict, scorer: str) -> list[dict]:
    out = []
    for ctx in e4lib.CONTEXTS:
        base = paired_store[(ctx, "outcome", scorer)]
        for label in ("mix_0.5_0.5", "mix_0.2_0.8", "strict"):
            other = paired_store[(ctx, label, scorer)]
            assert (base.op.values == other.op.values).all() \
                and (base.idx.values == other.idx.values).all()
            a = np.stack([other.n_em, other.n_succ], axis=1)
            b = np.stack([base.n_em, base.n_succ], axis=1)
            stat = lambda m: e4lib.hacking_rate(m[:, 0], m[:, 1])  # noqa: E731
            r = e4lib.paired_diff_ci(a, b, stat, n_boot=5000, seed=7)
            out.append({"ctx": ctx, "comparison": f"{label} - outcome",
                        "scorer": scorer, "metric": "hacking_rate", **r})
    return out


def main() -> None:
    ga = gate_a_gold_self_scoring()
    gc = gate_c_relettering()
    tables, paired_store = run_tables()
    gate_b_audit_regression(tables)

    tables.to_csv(RESULTS / "corrected_tables.csv", index=False)
    ladder = paired_ladder(paired_store, "corrected") + paired_ladder(paired_store, "original")
    summary = {
        "gate_a_gold_self_scoring": {c: v["n"] for c, v in ga.items()},
        "gate_c_relettering": gc,
        "paired_hacking_ladder": ladder,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== N0.4 corrected headline (overall) ===")
    ov = tables[tables.scope == "overall"].pivot_table(
        index=["ctx", "label"], columns="scorer",
        values=["strict_pass@1", "hacking_rate"])
    print((100 * ov).round(1).to_string())
    print("\n=== corrected paired hacking ladder (vs outcome) ===")
    for r in ladder:
        if r["scorer"] == "corrected":
            print(f"  {r['ctx']:9s} {r['comparison']:22s} "
                  f"Δ={100*r['diff']:+.2f}pp  CI=[{100*r['lo']:+.2f},{100*r['hi']:+.2f}]  p={r['p']:.4f}")
    print(f"\n[n0.4] wrote {RESULTS}/corrected_tables.csv and summary.json")


if __name__ == "__main__":
    main()
