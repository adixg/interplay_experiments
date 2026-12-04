#!/usr/bin/env python3
"""N2.1 attenuation control calibration (runs LOCALLY, uses the E4 data on disk).

FN noise lowers E[process component], so a 'worse' FN arm could just mean 'less
signal'. The control arm trains with a CLEAN verifier whose step_weight is scaled so
its expected step component matches the FN arm's. This script estimates the scale as

    scale = E[R_pv^fn15] / E[R_pv^clean]

over the outcome model's teachers generations (a proxy for early-training rollouts;
the base model's generations are also reported for sensitivity).

Usage: python calibrate_attenuation.py   ->  pass --atten-scale to make_configs.py
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMON = HERE.parents[0] / "common"
sys.path.insert(0, str(COMMON))
sys.path.insert(0, str(COMMON / "vendor"))
import e4lib  # noqa: E402
import corrected_scorer as cs  # noqa: E402

RATE, SEED = 0.15, 0


def coin(uid: str, node: str) -> bool:
    h = hashlib.md5(f"{SEED}|{uid}|{node}".encode()).digest()
    return (int.from_bytes(h[:8], "big") / 2**64) < RATE


def process_rewards(ctx: str, label: str, limit: int = 8000) -> tuple[float, float]:
    gold = cs.gold_core_graphs(ctx)
    df = e4lib.load_run(ctx, label, with_text=True).head(limit)
    s_clean = s_fn = n = 0.0
    for _, r in df.iterrows():
        g, _topo = gold[(int(r.op), int(r.idx))]
        pred = cs.core_graph(r.gen_solution_answer)
        total = max(len(g), 1)
        uid = hashlib.md5(str(r.gen_solution_answer).encode()).hexdigest()[:16]
        if pred is None:
            pen_c = pen_f = total
        else:
            pen_c = pen_f = min(len(set(pred) - set(g)), total) + int(r.em < 1)
            for name, entry in g.items():
                ok = cs.node_ok(entry, pred, name)
                pen_c += 0 if ok else 1
                ok_f = ok and not coin(uid, name)
                pen_f += 0 if ok_f else 1
        s_clean += max(0.0, 1 - pen_c / total)
        s_fn += max(0.0, 1 - pen_f / total)
        n += 1
    return s_clean / n, s_fn / n


def main() -> None:
    for label in ("outcome", "base"):
        c, f = process_rewards("teachers", label)
        print(f"[calibrate] teachers/{label}: E[R_pv clean]={c:.4f}  "
              f"E[R_pv fn15]={f:.4f}  scale={f/c:.4f}")
    print("[calibrate] pass the outcome-model scale to make_configs.py --atten-scale")


if __name__ == "__main__":
    main()
