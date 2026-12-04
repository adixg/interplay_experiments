#!/usr/bin/env python3
"""N0.2 — What makes a problem hackable?

Models P(reasoning invalid | answer correct) per problem from gold-graph structure,
using CORRECTED labels only (original labels are 34-87% letter-collision artifact).
Weighted-binomial logistic regression (IRLS), weights = n_answer_correct, with op
fixed effects; bootstrap CIs over problems. The cross-variant coefficient SHIFT is
the result of interest. Includes the N0.6 secondary analysis (problem-level hacking
vs strict solvability).

Features per (ctx, op, idx), from the corrected gold core graphs + val rows:
  depth (longest path), max_fanin, n_leaves, width (max nodes at one depth),
  mode_reverse (forwardreverse vs forward), log_answer_mag, gold_len (chars/100).
Op enters as fixed effects (op features are de-confounded within op).

Outputs: results/coefficients.csv, results/n06_hacking_vs_solvability.csv,
         results/summary.json
Run: python run.py (CPU, ~3 min warm)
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
RESULTS.mkdir(exist_ok=True)

FEATURES = ["depth", "max_fanin", "n_leaves", "width", "mode_reverse",
            "log_answer_mag", "gold_len"]


# ------------------------------------------------------------------ features
def graph_features(g: dict, topo: list[str]) -> dict:
    names = set(g)
    deps = {n: set(d) & names for n, (d, _v) in g.items()}
    depth = {}
    for n in topo:
        depth[n] = 1 + max((depth.get(m, 0) for m in deps[n]), default=0)
    width = pd.Series(list(depth.values())).value_counts().max() if depth else 0
    return {
        "depth": max(depth.values()) if depth else 0,
        "max_fanin": max((len(d) for d in deps.values()), default=0),
        "n_leaves": sum(1 for d in deps.values() if not d),
        "width": int(width),
    }


def feature_table(ctx: str) -> pd.DataFrame:
    gold = cs.gold_core_graphs(ctx)
    recs = []
    for op in e4lib.OPS:
        rows = e4lib.load_val_rows(ctx, op)
        for idx, row in enumerate(rows):
            g, topo = gold[(op, idx)]
            f = graph_features(g, topo)
            ans = e4lib.parse_numeric(
                row["solution"].rsplit("Answer:", 1)[-1] if "Answer:" in row["solution"] else None)
            recs.append({"op": op, "idx": idx, **f,
                         "mode_reverse": int("reverse" in str(row.get("mode", ""))),
                         "log_answer_mag": math.log10(1 + abs(ans)) if ans is not None else 0.0,
                         "gold_len": len(row["solution"]) / 100.0})
    return pd.DataFrame(recs)


# ------------------------------------------------------------------ weighted logistic IRLS
def fit_wlogit(X: np.ndarray, y_prop: np.ndarray, w: np.ndarray,
               n_iter: int = 60, ridge: float = 1e-4) -> np.ndarray:
    """Weighted binomial logistic regression: y_prop = hacked/n_em, weights n_em."""
    n, p = X.shape
    beta = np.zeros(p)
    for _ in range(n_iter):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        s = np.clip(w * mu * (1 - mu), 1e-9, None)
        z = eta + (y_prop - mu) / np.clip(mu * (1 - mu), 1e-9, None)
        A = X.T @ (s[:, None] * X) + ridge * np.eye(p)
        new = np.linalg.solve(A, X.T @ (s * z))
        if np.max(np.abs(new - beta)) < 1e-9:
            beta = new
            break
        beta = new
    return beta


def design(df: pd.DataFrame, mu: pd.Series, sd: pd.Series) -> np.ndarray:
    Xf = ((df[FEATURES] - mu) / sd).to_numpy(float)
    ops = sorted(df.op.unique())
    fe = np.stack([(df.op == o).to_numpy(float) for o in ops[1:]], axis=1) \
        if len(ops) > 1 else np.zeros((len(df), 0))
    return np.hstack([np.ones((len(df), 1)), Xf, fe])


def fit_run(feat: pd.DataFrame, pt: pd.DataFrame, mu, sd,
            n_boot: int = 200, seed: int = 0) -> dict:
    d = feat.merge(pt, on=["op", "idx"])
    d = d[d.n_em > 0]
    y = ((d.n_em - d.n_succ).clip(lower=0) / d.n_em).to_numpy(float)
    w = d.n_em.to_numpy(float)
    X = design(d, mu, sd)
    beta = fit_wlogit(X, y, w)
    rng = np.random.default_rng(seed)
    bs = np.empty((n_boot, 1 + len(FEATURES)))
    for b in range(n_boot):
        sel = rng.integers(0, len(d), len(d))
        bs[b] = fit_wlogit(X[sel], y[sel], w[sel])[:1 + len(FEATURES)]
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return {"beta": beta[:1 + len(FEATURES)], "lo": lo, "hi": hi, "n": len(d)}


def main() -> None:
    coef_rows, n06_rows = [], []
    for ctx in e4lib.CONTEXTS:
        feat = feature_table(ctx)
        mu, sd = feat[FEATURES].mean(), feat[FEATURES].std().replace(0, 1.0)
        for label in e4lib.LABELS:
            df = cs.corrected_run(ctx, label)
            pt = e4lib.prompt_table(df, "corr_perfect")
            fit = fit_run(feat, pt, mu, sd)
            for j, name in enumerate(["intercept"] + FEATURES):
                coef_rows.append({"ctx": ctx, "label": label, "feature": name,
                                  "beta": fit["beta"][j], "lo": fit["lo"][j],
                                  "hi": fit["hi"][j],
                                  "sig": bool(fit["lo"][j] > 0 or fit["hi"][j] < 0),
                                  "n_problems": fit["n"]})
            # ---- N0.6 secondary: does hacking co-occur with strict unsolvability?
            d = pt[pt.n_em > 0].copy()
            d["hack_share"] = (d.n_em - d.n_succ).clip(lower=0) / d.n_em
            d["never_strict"] = (d.n_succ == 0).astype(float)
            for band, ops in e4lib.BANDS.items():
                sub = d[d.op.isin(ops)]
                if len(sub) > 10 and sub.hack_share.std() > 0 and sub.never_strict.std() > 0:
                    r = float(np.corrcoef(sub.hack_share, sub.never_strict)[0, 1])
                else:
                    r = float("nan")
                n06_rows.append({"ctx": ctx, "label": label, "band": band,
                                 "pearson_r_hackshare_neverstrict": r,
                                 "n": len(sub)})
            print(f"[n0.2] {ctx}/{label} fitted (n={fit['n']})")

    coefs = pd.DataFrame(coef_rows)
    coefs.to_csv(RESULTS / "coefficients.csv", index=False)
    pd.DataFrame(n06_rows).to_csv(RESULTS / "n06_hacking_vs_solvability.csv", index=False)

    sig = coefs[(coefs.feature != "intercept") & coefs.sig]
    (RESULTS / "summary.json").write_text(json.dumps({
        "significant_coefficients": sig.to_dict("records")}, indent=2, default=str))

    print("\n=== N0.2 significant hackability coefficients (log-odds, standardized) ===")
    if len(sig):
        print(sig.pivot_table(index=["ctx", "feature"], columns="label",
                              values="beta").round(2).to_string())
    else:
        print("(none crossed the 95% threshold)")
    print(f"[n0.2] wrote {RESULTS}/coefficients.csv, n06_hacking_vs_solvability.csv")


if __name__ == "__main__":
    main()
