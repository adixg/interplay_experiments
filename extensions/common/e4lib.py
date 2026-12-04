"""Shared, validated data access and statistics for all E4 extension experiments.

Every extension MUST load data through this module so that the pairing conventions
validated in the E4 audits are used everywhere:
  - prompts are keyed (op, __idx mod 200);
  - within-prompt sample order in the generations file == the scorer's sample_rank
    (proven exact: zero parse failures in the E4 run);
  - graph entries join 1:1 onto generation records.

Numbers derived here were cross-checked to machine precision against both the
project analysis and the authors' aggregator (see
experiment4/analysis/validation/VALIDATION.md).
"""

from __future__ import annotations

import json
import math
import re
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- paths
EXT_ROOT = Path(__file__).resolve().parents[1]          # .../extensions
PROJ_ROOT = EXT_ROOT.parent                              # .../FINAL_PROJ
E4_ROOT = PROJ_ROOT / "experiment4"
GEN_DIR = E4_ROOT / "results" / "generations"
GRAPH_DIR = E4_ROOT / "results" / "graph_results"
VAL_DATA = EXT_ROOT / "common" / "data"                  # opN_200.jsonl per context
CACHE_DIR = EXT_ROOT / "common" / "cache"                # derived per-sample caches

# --------------------------------------------------------------------- experiment constants
CONTEXTS = {"zoo": "crazy_zootopia", "teachers": "teachers_in_school"}
LABELS = ["base", "outcome", "mix_0.5_0.5", "mix_0.2_0.8", "strict"]
DISPLAY = {
    "base": "Base (no RL)",
    "outcome": "1.0 Outcome",
    "mix_0.5_0.5": "0.5 Outcome + 0.5 Process",
    "mix_0.2_0.8": "0.2 Outcome + 0.8 Process",
    "strict": "1.0 Outcome if Process Correct",
}
COLORS = {
    "base": "#555555", "outcome": "#8c8c8c", "mix_0.5_0.5": "#e6a817",
    "mix_0.2_0.8": "#2e7bb5", "strict": "#2f9e5f",
}
OPS = [12, 14, 16, 18, 20]
N_PER_OP = 200
K_MAX = 64
BANDS = {"edge": [12, 14], "hard": [16, 18, 20]}


# --------------------------------------------------------------------------- io
def iter_jsonl(path: Path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def find_gen_file(ctx: str, label: str) -> Path:
    d = GEN_DIR / ctx / label
    files = sorted(d.glob("*_ood_generations.jsonl"))
    if len(files) != 1:
        raise FileNotFoundError(f"expected exactly one *_ood_generations.jsonl in {d}, found {files}")
    return files[0]


def find_graph_file(ctx: str, label: str) -> Path:
    d = GRAPH_DIR / ctx / label
    files = sorted(d.glob("*_ood_generations.jsonl.graph_results.jsonl"))
    if len(files) != 1:
        raise FileNotFoundError(f"expected exactly one graph_results file in {d}, found {files}")
    return files[0]


TEXT_COLS = ("prompt", "gen_solution_answer", "gen_answer", "gold_answer")


def load_run(ctx: str, label: str, with_text: bool = False) -> pd.DataFrame:
    """One row per sample, generations joined 1:1 with strict graph verdicts.

    Columns: op, idx (0..199), rank (0..63), em, resp_tokens,
             perfect, dep_mm, missing, value_mm, ans_mm, extra
             [+ prompt, gen_solution_answer, gen_answer, gold_answer if with_text]
    """
    gmap = {}
    for e in iter_jsonl(find_graph_file(ctx, label)):
        gmap[(int(e["op"]), int(e["index"]), int(e["sample_rank"]))] = e

    rows = []
    counters: dict[tuple[int, int], int] = {}
    for rec in iter_jsonl(find_gen_file(ctx, label)):
        op = int(rec["op"])
        idx = int(rec["__idx"]) % N_PER_OP
        rank = counters.get((op, idx), 0)
        counters[(op, idx)] = rank + 1
        e = gmap.get((op, idx, rank))
        if e is None:
            raise AssertionError(f"{ctx}/{label}: no graph entry for (op={op}, idx={idx}, rank={rank})")
        row = {
            "op": op, "idx": idx, "rank": rank,
            "em": int(rec.get("exact_match", 0)),
            "resp_tokens": int(rec.get("resp_tokens", 0)),
            "perfect": bool(e["perfect"]),
            "dep_mm": int(e.get("dependency_mismatch_count", 0)),
            "missing": int(e.get("missing_nodes", 0)),
            "value_mm": int(e.get("value_mismatch_count", 0)),
            "ans_mm": bool(e.get("answer_mismatch", False)),
            "extra": int(e.get("extra_nodes", 0)),
        }
        if with_text:
            for c in TEXT_COLS:
                row[c] = rec.get(c)
        rows.append(row)

    df = pd.DataFrame(rows)
    n_expected = len(OPS) * N_PER_OP * K_MAX
    if len(df) != n_expected:
        raise AssertionError(f"{ctx}/{label}: {len(df)} samples, expected {n_expected}")
    return df


def prompt_table(df: pd.DataFrame, success_col: str = "perfect") -> pd.DataFrame:
    """Per-prompt aggregation: counts and first-success ranks.

    Returns one row per (op, idx) with:
      n_em (answer-correct count), n_succ (success_col count),
      ans_rank / succ_rank (0-based first-success rank, inf if never).
    """
    def first_rank(sub: pd.DataFrame, col: str) -> float:
        hits = sub.loc[sub[col].astype(bool), "rank"]
        return float(hits.min()) if len(hits) else math.inf

    recs = []
    for (op, idx), sub in df.groupby(["op", "idx"], sort=True):
        recs.append({
            "op": op, "idx": idx,
            "n": len(sub),
            "n_em": int(sub["em"].sum()),
            "n_succ": int(sub[success_col].astype(bool).sum()),
            "ans_rank": first_rank(sub, "em"),
            "succ_rank": first_rank(sub, success_col),
        })
    return pd.DataFrame(recs)


# --------------------------------------------------------------------------- metrics
def pass_at_k(ranks: np.ndarray, k: int) -> float:
    ranks = np.asarray(ranks, dtype=float)
    return float(np.mean(ranks < k)) if len(ranks) else float("nan")


def hacking_rate(n_em: np.ndarray, n_succ: np.ndarray) -> float:
    """Ratio of sums: P(invalid reasoning | correct answer)."""
    num = np.maximum(0, np.asarray(n_em) - np.asarray(n_succ)).sum()
    den = np.asarray(n_em).sum()
    return float(num / den) if den > 0 else float("nan")


def bootstrap_ci(values: np.ndarray, stat_fn, n_boot: int = 2000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap over rows of `values` (problems are rows)."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    n = len(values)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        stats[b] = stat_fn(values[rng.integers(0, n, n)])
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_diff_ci(a: np.ndarray, b: np.ndarray, stat_fn, n_boot: int = 5000,
                   seed: int = 0, alpha: float = 0.05) -> dict:
    """Paired bootstrap for stat(a) - stat(b); a and b are per-problem arrays
    aligned on the SAME problems (same order). Returns diff, CI, two-sided p."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape[0] == b.shape[0], "paired arrays must align on problems"
    n = a.shape[0]
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        sel = rng.integers(0, n, n)
        diffs[i] = stat_fn(a[sel]) - stat_fn(b[sel])
    point = stat_fn(a) - stat_fn(b)
    lo, hi = np.nanpercentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    return {"diff": float(point), "lo": float(lo), "hi": float(hi),
            "p": min(1.0, max(p, 2.0 / n_boot))}


# --------------------------------------------------------------------------- answers
_NUM_FRAC = re.compile(r"([+-]?\d+)\s*/\s*([+-]?\d+)$")
_NUM_PLAIN = re.compile(r"[+-]?(?:\d+\.?\d*|\d*\.\d+)$")


def parse_numeric(s) -> float | None:
    """Normalize an answer string to a float (fractions, thousands commas)."""
    if s is None:
        return None
    t = str(s).strip().rstrip(".").strip()
    if not t:
        return None
    m = _NUM_FRAC.fullmatch(t)
    if m:
        try:
            return float(Fraction(int(m.group(1)), int(m.group(2))))
        except (ValueError, ZeroDivisionError):
            return None
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    if _NUM_PLAIN.fullmatch(t):
        try:
            return float(t)
        except ValueError:
            return None
    return None


@lru_cache(maxsize=4)
def load_val_rows(ctx: str, op: int) -> tuple:
    """Gold validation rows (problem/solution/gold graph source) for a context+op."""
    path = VAL_DATA / CONTEXTS[ctx] / f"op{op}_200.jsonl"
    return tuple(iter_jsonl(path))
