"""E2 analysis from per-sample graph results (corrected scorer).

Computes unbiased pass@k, 95% bootstrap intervals over problems, paired differences,
a split by problem type (forward vs solve-for-x), reward-hacking rates, error types,
and the format-confusion counts from the op-4 sample solutions.
"""
import glob
import json
import os
import re
import sys
from collections import Counter
from math import comb

import numpy as np

SCORES, VAL, SAMPLES, OUT = sys.argv[1:5]
CKS = ["seed0.1_base", "seed0.1_rl", "seed1_base", "seed1_rl", "seed10_base", "seed10_rl"]
OPS = [4, 6, 8, 10, 12, 14, 16, 18, 20]
BANDS = {"op 4-10": [4, 6, 8, 10], "op 12-14": [12, 14], "op 16-20": [16, 18, 20]}
N, B = 64, 2000

def val_file(op):
    for name in (f"op{op}_200.jsonl", f"op{op}.jsonl"):
        if os.path.exists(f"{VAL}/{name}"):
            return f"{VAL}/{name}"
    raise FileNotFoundError(f"no validation file for op {op} in {VAL}")


val = {op: [json.loads(l) for l in open(val_file(op))] for op in OPS}
solve_x = {op: np.array([r["mode"] != "normalforward" for r in val[op]]) for op in OPS}

strict, answer, errs = {}, {}, {}
for ck in CKS:
    s = {op: np.zeros((200, N), bool) for op in OPS}
    a = {op: np.zeros((200, N), bool) for op in OPS}
    e = Counter()
    for f in glob.glob(f"{SCORES}/{ck}/*.graph_results.jsonl"):
        for line in open(f):
            r = json.loads(line)
            op, i, k = int(r["op"]), r["index"], r["sample_rank"]
            s[op][i, k] = r["perfect"]
            a[op][i, k] = not r["answer_mismatch"]
            if op in BANDS["op 4-10"]:
                t = "solve-x" if solve_x[op][i] else "forward"
                e[t, "n"] += 1
                e[t, "wrong answer"] += r["answer_mismatch"]
                e[t, "wrong value"] += r["value_mismatch_count"] > 0
                e[t, "wrong dependency"] += r["dependency_mismatch_count"] > 0
                e[t, "missing step"] += r["missing_nodes"] > 0
    strict[ck], answer[ck], errs[ck] = s, a, e


def per_problem(m, k):
    c = m.sum(1)
    if k == 1:
        return c / N
    return np.array([1.0 if N - ci < k else 1 - comb(N - ci, k) / comb(N, k) for ci in c])


rng = np.random.default_rng(0)
boot = {op: rng.integers(0, 200, size=(B, 200)) for op in OPS}  # shared indices -> paired differences


def band(data, ck, ops, k):
    v = [per_problem(data[ck][op], k) for op in ops]
    pt = np.concatenate(v).mean() * 100
    draws = np.concatenate([vi[boot[op]] for vi, op in zip(v, ops)], axis=1).mean(1) * 100
    return pt, draws


def ci(d):
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


res = {"bands": {}, "paired": {}, "per_op": {}, "per_op_mode": {}, "band_mode": {}, "hacking": {}, "errors": {}, "confusion": {}}
for ck in CKS:
    res["bands"][ck] = {}
    for b, ops in BANDS.items():
        for k in (1, 64):
            pt, d = band(strict, ck, ops, k)
            res["bands"][ck][f"{b} pass@{k}"] = [float(pt)] + ci(d)
for x, y in [("seed0.1_rl", "seed0.1_base"), ("seed1_rl", "seed1_base"), ("seed10_rl", "seed10_base"), ("seed1_rl", "seed10_rl")]:
    key = f"{x} - {y}"
    res["paired"][key] = {}
    for b, ops in BANDS.items():
        for k in (1, 64):
            px, dx = band(strict, x, ops, k)
            py, dy = band(strict, y, ops, k)
            res["paired"][key][f"{b} pass@{k}"] = [float(px - py)] + ci(dx - dy)
for ck in CKS:
    res["per_op"][ck] = {op: [float(per_problem(strict[ck][op], 1).mean() * 100), float(per_problem(strict[ck][op], 64).mean() * 100),
                              float(per_problem(answer[ck][op], 1).mean() * 100), float(per_problem(answer[ck][op], 64).mean() * 100)] for op in OPS}
    res["per_op_mode"][ck] = {op: {t: [float(per_problem(strict[ck][op][solve_x[op] == sel], 1).mean() * 100),
                                       float(per_problem(strict[ck][op][solve_x[op] == sel], 64).mean() * 100)]
                                   for t, sel in (("forward", False), ("solve-x", True))} for op in OPS}
    res["band_mode"][ck] = {}
    for b, ops in BANDS.items():
        for t, sel in (("forward", False), ("solve-x", True)):
            p1 = np.concatenate([per_problem(strict[ck][op][solve_x[op] == sel], 1) for op in ops]).mean() * 100
            p64 = np.concatenate([per_problem(strict[ck][op][solve_x[op] == sel], 64) for op in ops]).mean() * 100
            res["band_mode"][ck][f"{b} {t}"] = [float(p1), float(p64)]
    res["hacking"][ck] = {}
    for b, ops in BANDS.items():
        right = sum(answer[ck][op].sum() for op in ops)
        bad = sum((answer[ck][op] & ~strict[ck][op]).sum() for op in ops)
        res["hacking"][ck][b] = float(100 * bad / right) if right else None
    e = errs[ck]
    res["errors"][ck] = {t: {k: 100 * e[t, k] / e[t, "n"] for k in ["wrong answer", "wrong value", "wrong dependency", "missing step"]}
                         for t in ("forward", "solve-x")}

# Format confusion: does a forward-problem solution introduce an unknown x? (op-4 sample solutions)
X = re.compile(r"(?<![A-Za-z])x(?![A-Za-z])")
for ck in ["seed1_rl", "seed10_rl"]:
    c = Counter()
    for line in open(f"{SAMPLES}/{ck}_op4.jsonl"):
        r = json.loads(line)
        v = val[4][r["__idx"] % 200]
        t = "forward" if v["mode"] == "normalforward" else "solve-x"
        body = r["gen_solution_answer"].split("</solution>")[0]
        c[t, "n"] += 1
        c[t, "right"] += r["exact_match"]
        if t == "forward":
            hx = bool(X.search(body))
            c["fwd invents x"] += hx
            if not r["exact_match"]:
                c["fwd wrong"] += 1
                c["fwd wrong with x"] += hx
                m = re.search(r"=\s*(\d+)\*x\s*$", body.strip().rstrip("."))
                c["fwd answer = coefficient"] += bool(hx and m and m.group(1) == r["gen_answer"].strip())
                c["fwd answer is x"] += r["gen_answer"].strip() == "x"
    c["problems"] = len({json.loads(l)["__idx"] for l in open(f"{SAMPLES}/{ck}_op4.jsonl")})
    res["confusion"][ck] = {f"{k[0]} {k[1]}" if isinstance(k, tuple) else k: v for k, v in c.items()}

res["n_solve_x"] = {op: int(solve_x[op].sum()) for op in OPS}
json.dump(res, open(OUT, "w"), indent=1)
p = res["paired"]
print("strict pass@64, op 4-10 (corrected verifier):")
for ck in CKS:
    print(f"  {ck:13s} {res['bands'][ck]['op 4-10 pass@64'][0]:5.1f}")
for key in ("seed1_rl - seed1_base", "seed10_rl - seed10_base", "seed1_rl - seed10_rl"):
    v = p[key]["op 4-10 pass@64"]
    print(f"{key:24s} op 4-10 pass@64: {v[0]:+.1f} pp [{v[1]:+.1f}, {v[2]:+.1f}]")
c = res["confusion"]["seed10_rl"]
print(f"10% RL, op-4 forward solutions that invent an unknown x: {100 * c['fwd invents x'] / c['forward n']:.0f}%")
