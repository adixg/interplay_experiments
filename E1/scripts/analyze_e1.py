"""E1 analysis: every number of the E1 report, computed from the scored samples and written to one JSON file.

Models: the released base model, the four released RL models trained from it (op 7-10, 9-12, 11-14, 17-20) and
Mid 11-14, on the validation set (op 2-20, 200 problems per op, 64 samples per problem).

Reads, under --root:
  data/composition/val/op{2..20}-200.jsonl         validation problems
  results/e1/{base,mt11-14,e1_rl/<range>}          generations (scripts/eval_checkpoints.py)
  results/e1/{base_strict,mt11-14_strict,e1_rl_strict/<range>}                    corrected scorer
  results/e1/{base_strict_original,mt11-14_strict_original,e1_rl_strict_original/<range>}   released scorer

Usage:  python scripts/analyze_e1.py [--root .] [--out results/e1/numbers.json]
"""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
ap.add_argument("--out", type=Path, default=None, help="default: <root>/results/e1/numbers.json")
args = ap.parse_args()
R = args.root / "results/e1"
OUT = args.out or R / "numbers.json"

N, OPS = 64, list(range(2, 21))
KEYS = [(o, i) for o in OPS for i in range(200)]
OPARR = np.array([k[0] for k in KEYS])
BANDS = {"id": OPARR <= 10, "edge": (OPARR >= 11) & (OPARR <= 14), "hard": OPARR >= 15}
RL = ["op7-10", "op9-12", "op11-14", "op17-20"]
MODELS = {  # name: (generations, file prefix, corrected scores, released scores)
    "base": ("base", "base", "base_strict", "base_strict_original"),
    **{m: (f"e1_rl/{m}", f"{m}_uniform", f"e1_rl_strict/{m}", f"e1_rl_strict_original/{m}") for m in RL},
    "mid": ("mt11-14", "checkpoint-1907", "mt11-14_strict", "mt11-14_strict_original")}

VAL = {}
for o in OPS:
    for i, line in enumerate(open(args.root / f"data/composition/val/op{o}-200.jsonl")):
        VAL[o, i] = json.loads(line)
UNK = np.array([VAL[k]["mode"] == "forwardreverse" for k in KEYS])   # problems with an unknown x

# the final equation the model writes, e.g. "We know r = 12, so we have 3*x + 3 = 12 and we solve it ..."
EQ = re.compile(r"so we have (.+?) and we solve it")


def equation_holds(solution, answer):
    """True if the model's final equation is solved by `answer`; None if there is no readable final equation."""
    m = EQ.search(solution)
    if not m or not re.fullmatch(r"[0-9x+\-*/() .=]+", m.group(1)) or "=" not in m.group(1):
        return None
    left, right = m.group(1).split("=")[-2:]
    try:
        x = {"x": Fraction(answer)}
        return eval(left, {}, x) == eval(right, {}, x)
    except Exception:
        return None


def load(m):
    """Per problem: answer-only / corrected / released correct counts, the answers given, whether the final equation
    of wrong answers to problems with an unknown is right, and response lengths. Problems are matched on
    (op, __idx % 200), and the generation file and both score files must agree line by line."""
    gen, pre, strict, orig = MODELS[m]
    c = {x: defaultdict(int) for x in ("answer", "strict", "orig")}
    n, ans, eq, tok, trunc = defaultdict(int), defaultdict(Counter), defaultdict(Counter), defaultdict(int), 0
    for sp in ("id", "ood"):
        f = f"{pre}_{sp}_generations.jsonl"
        files = [open(R / gen / f), open(R / strict / f"{f}.graph_results.jsonl"), open(R / orig / f"{f}.graph_results.jsonl")]
        for g, a, b in zip(*files, strict=True):
            g, a, b = json.loads(g), json.loads(a), json.loads(b)
            k = (int(g["op"]), g["__idx"] % 200)
            assert k == (int(a["op"]), a["index"]) == (int(b["op"]), b["index"]), (m, k)
            n[k] += 1
            c["answer"][k] += g["exact_match"] == 1
            c["strict"][k] += bool(a["perfect"])
            c["orig"][k] += bool(b["perfect"])
            ans[k][g["gen_answer"]] += 1
            tok[k] += g["resp_tokens"]
            trunc += g["resp_tokens"] >= 1024
            if g["exact_match"] != 1 and VAL[k]["mode"] == "forwardreverse":
                eq[k][equation_holds(g["gen_solution_answer"], g["gold_answer"])] += 1
    assert set(n) == set(KEYS) and set(n.values()) == {N}, m
    return {**{x: np.array([v.get(k, 0) for k in KEYS]) for x, v in c.items()},
            "ans": dict(ans), "eq": dict(eq), "tok": np.array([tok[k] / N for k in KEYS]), "trunc": trunc}


D = {m: load(m) for m in MODELS}
PK = {k: np.array([1 - math.comb(N - s, k) / math.comb(N, k) for s in range(N + 1)]) for k in (1, 2, 4, 8, 16, 32, 64)}


def boot(v):
    """mean and 95% interval (%), bootstrap over problems"""
    b = v[np.random.default_rng(0).integers(0, len(v), (4000, len(v)))].mean(1)
    return [round(100 * float(x), 1) + 0.0 for x in (v.mean(), *np.percentile(b, [2.5, 97.5]))]


def pct(v):
    return round(100 * float(v), 1)


num = {"n_samples_per_model": N * len(KEYS), "bands": {}, "diff_from_base": {}, "per_op": {}, "per_op_scores": {}, "curves": {}}
for m in MODELS:
    num["bands"][m] = {sc: {b: {k: boot(PK[k][D[m][sc]][mask]) for k in (1, 64)} for b, mask in BANDS.items()}
                       for sc in ("strict", "orig", "answer")}
    if m != "base":   # paired: both models on the same problems
        num["diff_from_base"][m] = {sc: {b: {k: boot(PK[k][D[m][sc]][mask] - PK[k][D["base"][sc]][mask]) for k in (1, 64)}
                                         for b, mask in BANDS.items()} for sc in ("strict", "orig", "answer")}
    num["per_op"][m] = {o: [pct(PK[k][D[m]["strict"]][OPARR == o].mean()) for k in (1, 64)] for o in OPS}
    num["curves"][m] = {b: {k: pct(PK[k][D[m]["strict"]][mask].mean()) for k in PK} for b, mask in BANDS.items()}
for m in ("base", "mid"):
    num["per_op_scores"][m] = {sc: {o: [pct(PK[k][D[m][sc]][OPARR == o].mean()) for k in (1, 64)] for o in OPS}
                               for sc in ("strict", "orig", "answer")}

# scorer comparison, answer-only vs strict, and other per-model checks
num["scorer"] = {m: {sc: {"unknown_op11-20": {k: pct(PK[k][D[m][sc]][(OPARR >= 11) & UNK].mean()) for k in (1, 64)},
                          "none_op11-20": {k: pct(PK[k][D[m][sc]][(OPARR >= 11) & ~UNK].mean()) for k in (1, 64)}}
                     for sc in ("strict", "orig")} for m in MODELS}
num["samples_changed_by_fix_without_unknown"] = {m: int(np.abs(D[m]["strict"] - D[m]["orig"])[~UNK].sum()) for m in MODELS}
num["answer_correct_but_not_strict"] = {m: {b: pct(1 - D[m]["strict"][mask].sum() / D[m]["answer"][mask].sum())
                                            for b, mask in BANDS.items()} for m in MODELS}
far = [k for k in KEYS if k[0] >= 14]
num["share_answer_4_op14-20"] = {m: round(100 * sum(D[m]["ans"][k].get("4", 0) for k in far) / (N * len(far)), 1) for m in MODELS}
num["strictly_correct_samples_op17-20"] = {m: int(D[m]["strict"][OPARR >= 17].sum()) for m in MODELS}
num["samples_op17-20"] = int((OPARR >= 17).sum() * N)
num["mean_tokens_op17-20"] = {m: round(float(D[m]["tok"][OPARR >= 17].mean())) for m in MODELS}
num["samples_at_token_limit"] = {m: D[m]["trunc"] for m in MODELS}

# problems with an unknown: op 4-10 (op 2-3 have almost none) and op 17-20 (the op 17-20 RL range)
gold = {k: VAL[k]["solution"].split("Answer: ")[-1].strip().rstrip(".") for k in KEYS}
easy, deep = (OPARR >= 4) & (OPARR <= 10), OPARR >= 17
num["unknown"] = {"n_problems_easy": int((easy & UNK).sum()), "n_problems_deep": int((deep & UNK).sum())}
for m in ["base"] + RL:
    u = num["unknown"].setdefault(m, {})
    for name, mask in (("easy", easy), ("deep", deep)):
        for lab, sel in (("unknown", mask & UNK), ("none", mask & ~UNK)):
            u[f"{name}_{lab}"] = {"answer": round(100 * float(D[m]["answer"][sel].mean()) / N, 1),
                                  "strict": round(100 * float(D[m]["strict"][sel].mean()) / N, 1),
                                  "strict64": pct(PK[64][D[m]["strict"]][sel].mean())}
        ks = [k for k, s in zip(KEYS, mask & UNK) if s]
        tot, hit, given = Counter(), Counter(), Counter()
        for k in ks:
            tot[gold[k]] += N
            hit[gold[k]] += D[m]["ans"][k].get(gold[k], 0)
            given.update(D[m]["ans"][k])
        u[f"{name}_by_true"] = {t: round(100 * hit[t] / tot[t], 1) for t in ("1", "2", "3", "4")}
        u[f"{name}_given"] = {t: round(100 * given[t] / sum(tot.values()), 1) for t in ("1", "2", "3", "4")}
        if m == "base":
            num["unknown"][f"{name}_true"] = {t: round(100 * tot[t] / sum(tot.values()), 1) for t in ("1", "2", "3", "4")}
        if name == "easy":
            e = sum((D[m]["eq"].get(k, Counter()) for k in ks), Counter())
            wrong = sum(e.values())
            low = sum(v for k in ks for a, v in D[m]["ans"][k].items() if a.isdigit() and int(a) < int(gold[k]))
            u["easy_wrong_pct"] = round(100 * wrong / (N * len(ks)), 1)
            u["easy_wrong_n"] = wrong
            u["easy_wrong_equation_right_pct"] = round(100 * e[True] / wrong, 1)
            u["easy_wrong_answer_too_low_pct"] = round(100 * low / wrong, 1)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(num, indent=1))
print("wrote", OUT)
for m in MODELS:
    print(f"{m:8s}", "  ".join(f"{b} {num['bands'][m]['strict'][b][1][0]:5.1f}/{num['bands'][m]['strict'][b][64][0]:5.1f}" for b in BANDS))
