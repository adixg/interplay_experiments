"""Artifact-corrected strict scoring ("verifier v2") + per-sample structure cache.

The authors' SolutionParser leaks single letters from English prose in the final
equation tail into dependency sets (letter-collision artifact; experiment4/REPORT.md
§3.4). Validated correction (E4 qualitative audit): strip the equation tail from BOTH
gold and predicted solutions before parsing, then compare named nodes on
(dependencies, value), lenient where the gold value is only resolved inside the
stripped tail (reverse-mode unknowns).

One parse pass per run computes and caches, per sample:
  corr_perfect   artifact-corrected strict correctness (needs em too)
  struct_hash    canonical structure hash: sorted (name, sorted dep-names) pairs,
                 values EXCLUDED (for N0.1 structural diversity)
  n_nodes        parsed node count (solution length covariate)
  prefix_frac    fraction of the gold topological order realized correctly before
                 the first divergence (for N0.7); 1.0 if the whole gold graph is
                 correct, 0.0 if the very first gold node already fails

Usage:
    from corrected_scorer import corrected_run, gold_core_graphs
    df = corrected_run("teachers", "strict")   # cached after first call
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
import e4lib  # noqa: E402
from solution_dependency_graph import SolutionParser  # noqa: E402

TAIL_RE = re.compile(r"We know\b.*$", re.DOTALL)
VALUE_TOL = 1e-6

_parser = SolutionParser()


# ------------------------------------------------------------------ core parsing
def core_graph(text: str) -> dict | None:
    """Parse with the equation tail removed; {name: (frozenset(dep-names), value)}."""
    try:
        parsed = _parser.parse(TAIL_RE.sub("", text or ""))
        g = _parser.build_graph(parsed)
    except Exception:
        return None
    return {n: (frozenset(i.dependencies), i.value) for n, i in g.nodes.items()}


def struct_hash(graph: dict | None) -> str:
    """Canonical structure-only hash (names + dependency names, no values)."""
    if not graph:
        return "EMPTY"
    canon = sorted((n, tuple(sorted(d))) for n, (d, _v) in graph.items())
    return hashlib.md5(repr(canon).encode()).hexdigest()[:12]


def node_ok(gold_entry, pred: dict, name: str) -> bool:
    gd, gv = gold_entry
    if name not in pred:
        return False
    pdep, pv = pred[name]
    if gd != pdep:
        return False
    if gv is None:
        return True  # gold value resolved only in the stripped tail (reverse mode)
    return pv is not None and abs(gv - pv) <= VALUE_TOL


def core_perfect(gold: dict, pred: dict | None) -> bool:
    if pred is None:
        return False
    return all(node_ok(gold[n], pred, n) for n in gold)


def topo_order(gold: dict) -> list[str]:
    """Deterministic topological order over gold dep-names (alphabetical among
    free nodes; deps outside the graph ignored). Recomputes the free set each
    iteration — reviewer-verified valid on all 2,000 real gold graphs."""
    names = set(gold)
    deps = {n: set(d) & names for n, (d, _v) in gold.items()}
    order: list[str] = []
    while len(order) < len(names):
        free = sorted(m for m in names - set(order) if not deps[m])
        if not free:  # cycle fallback (never hit on real data)
            order += sorted(names - set(order))
            break
        n = free[0]
        order.append(n)
        for m in names - set(order):
            deps[m].discard(n)
    return order


def prefix_frac(gold: dict, gold_topo: list[str], pred: dict | None) -> float:
    if pred is None:
        return 0.0
    ok = 0
    for name in gold_topo:
        if node_ok(gold[name], pred, name):
            ok += 1
        else:
            break
    return ok / max(1, len(gold_topo))


def gold_core_graphs(ctx: str) -> dict:
    """{(op, idx): (core graph, topo order)} for all eval problems of a context."""
    gold = {}
    for op in e4lib.OPS:
        for idx, row in enumerate(e4lib.load_val_rows(ctx, op)):
            g = core_graph(row["solution"])
            if g is None:
                raise RuntimeError(f"gold solution unparseable: {ctx} op{op} idx{idx}")
            gold[(op, idx)] = (g, topo_order(g))
    return gold


# ------------------------------------------------------------------ batch scoring
_WORKER_GOLD: dict = {}

CACHE_VERSION = 3  # bump when per-sample fields change (v3: topo_order fix)


def _init_worker(gold):
    global _WORKER_GOLD
    _WORKER_GOLD = gold


def _score_chunk(chunk):
    out = []
    for op, idx, em, text in chunk:
        g, gtopo = _WORKER_GOLD[(op, idx)]
        pred = core_graph(text)
        cp = core_perfect(g, pred)
        out.append((bool(cp and em), struct_hash(pred),
                    len(pred) if pred else 0,
                    round(prefix_frac(g, gtopo, pred), 6)))
    return out


def corrected_run(ctx: str, label: str, workers: int = 6,
                  cache_dir: Path | None = None) -> pd.DataFrame:
    """e4lib.load_run(with_text) + columns corr_perfect, struct_hash, n_nodes,
    prefix_frac (cached per run)."""
    cache_dir = cache_dir or e4lib.CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"corr_v{CACHE_VERSION}_{ctx}_{label}.json"

    df = e4lib.load_run(ctx, label, with_text=True)
    if cache.exists():
        recs = json.loads(cache.read_text())
        if len(recs) != len(df):
            raise AssertionError(f"stale cache {cache}: {len(recs)} != {len(df)}")
    else:
        gold = gold_core_graphs(ctx)
        items = list(zip(df["op"], df["idx"], df["em"].astype(bool),
                         df["gen_solution_answer"]))
        chunks = [items[i:i + 2000] for i in range(0, len(items), 2000)]
        recs = []
        with Pool(processes=workers, initializer=_init_worker, initargs=(gold,)) as pool:
            for res in pool.imap(_score_chunk, chunks):
                recs.extend(res)
        cache.write_text(json.dumps(recs))

    df["corr_perfect"] = pd.Series([r[0] for r in recs], index=df.index, dtype=bool)
    df["struct_hash"] = pd.Series([r[1] for r in recs], index=df.index)
    df["n_nodes"] = pd.Series([r[2] for r in recs], index=df.index, dtype=int)
    df["prefix_frac"] = pd.Series([r[3] for r in recs], index=df.index, dtype=float)
    return df


if __name__ == "__main__":
    ctx, label = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("teachers", "strict")
    df = corrected_run(ctx, label)
    pt_o = e4lib.prompt_table(df, "perfect")
    pt_c = e4lib.prompt_table(df, "corr_perfect")
    print(f"{ctx}/{label}: strict p@1 orig={e4lib.pass_at_k(pt_o.succ_rank.to_numpy(),1):.3f} "
          f"corr={e4lib.pass_at_k(pt_c.succ_rank.to_numpy(),1):.3f} | "
          f"hack orig={e4lib.hacking_rate(pt_o.n_em, pt_o.n_succ):.3f} "
          f"corr={e4lib.hacking_rate(pt_c.n_em, pt_c.n_succ):.3f}")
