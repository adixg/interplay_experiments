#!/usr/bin/env python3
"""Check the scorer fix (utils/solution_dependency_graph.py) against the authors' original parser
(utils/solution_dependency_graph_original.py). Strict criterion, extra steps allowed, as in our evaluation.

  1. Every reference solution scores 1.
  2. Every reference solution with its letters renamed (a consistent random renaming, x kept) scores 1. This is the
     direct test of the equation-sentence bug: the solution is unchanged, only its names differ.
  3. On one model's samples (default mt11-14): forward samples must not change; forward-reverse samples are compared
     with the earlier workaround (deleting the equation sentence before parsing, with the original parser).

Usage:  python scripts/check_scorer_fix.py [--model mt11-14|base]
"""
import argparse
import json
import random
import re
import string
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.answer import extract_answer  # noqa: E402
from utils import solution_dependency_graph as fixed  # noqa: E402
from utils import solution_dependency_graph_original as original  # noqa: E402
from utils.text_preprocess import compose_text  # noqa: E402

OPS = range(2, 21)
SOLVE = re.compile(r", so we have .*?(?=Solution:)", re.S)
LETTER = re.compile(r"(?<![^\W\d_])[A-Za-z](?![^\W\d_])")   # no letter on either side, accented letters included


def strict(response, gold_solution, answer, module, delete_sentence=False):
    """1 if the answer is right and every reference step is present with the right value and inputs (extras allowed)."""
    if extract_answer(response).strip().rstrip(".") != answer:
        return 0
    if delete_sentence:
        response, gold_solution = SOLVE.sub(". ", response), SOLVE.sub(". ", gold_solution)
    try:
        p = module.SolutionParser()
        gold = p.build_graph(p.parse(gold_solution))
        q = module.SolutionParser()
        pred = q.build_graph(q.parse(response))
        r = gold.compare(pred, value_tolerance=1e-6)
    except Exception:
        return 0
    return int(not (r["missing_in_pred"] or r["value_mismatches"] or r["dependency_mismatches"] or r["answer_mismatch"]))


def rename(text, rng):
    """Rename every standalone letter except x with one random one-to-one mapping."""
    letters = [c for c in string.ascii_letters if c != "x"]
    mapping = dict(zip(letters, rng.sample(letters, len(letters))))
    return LETTER.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mt11-14")
    args = ap.parse_args()
    val = {op: [json.loads(l) for l in open(ROOT / f"data/composition/val/op{op}-200.jsonl")] for op in OPS}
    rng = random.Random(0)
    ok = True

    c = Counter()
    for op in OPS:
        for row in val[op]:
            answer = row["solution"].rsplit("Answer:", 1)[1].strip().rstrip(".")
            ref = compose_text(row).split("<solution>", 1)[1].strip()
            renamed = rename(ref, rng)
            mode = row["mode"]
            c[mode, "n"] += 1
            for name, module in (("original", original), ("fixed", fixed)):
                c[mode, name, "as written"] += strict(ref, row["solution"], answer, module)
                c[mode, name, "renamed"] += strict(renamed, row["solution"], answer, module)
    print("[1, 2] reference solutions scoring 1 (as written / with letters renamed):")
    for mode in ("normalforward", "forwardreverse"):
        n = c[mode, "n"]
        print(f"    {mode:15s} original parser {c[mode, 'original', 'as written']:4d} / {c[mode, 'original', 'renamed']:4d}"
              f"   fixed parser {c[mode, 'fixed', 'as written']:4d} / {c[mode, 'fixed', 'renamed']:4d}   of {n}")
        ok &= c[mode, "fixed", "as written"] == n and c[mode, "fixed", "renamed"] == n

    prefix = "base" if args.model == "base" else "checkpoint-1907"
    t, diffs = Counter(), []
    for split in ("id", "ood"):
        gens = open(ROOT / "results/e1" / args.model / f"{prefix}_{split}_generations.jsonl")
        old = open(ROOT / "results/e1" / f"{args.model}_strict_original" / f"{prefix}_{split}_generations.jsonl.graph_results.jsonl")   # authors' parser
        for g_line, s_line in zip(gens, old):
            g, s = json.loads(g_line), json.loads(s_line)
            row = val[int(s["op"])][s["index"]]
            answer = row["solution"].rsplit("Answer:", 1)[1].strip().rstrip(".")
            response = g["gen_solution_answer"].rstrip() + " </answer>"   # the eval stops before "</answer>"
            before = strict(response, row["solution"], answer, original)
            after = strict(response, row["solution"], answer, fixed)
            workaround = strict(response, row["solution"], answer, original, delete_sentence=True)
            mode = row["mode"]
            t[mode, "n"] += 1
            t[mode, "before"] += before
            t[mode, "after"] += after
            t[mode, "fixed rejects, workaround accepts"] += after < workaround
            t[mode, "fixed accepts, workaround rejects"] += after > workaround
            if after != workaround and len(diffs) < 5:
                diffs.append((int(s["op"]), s["index"], s["sample_rank"], mode, after, workaround))
    print(f"[3] {args.model}: samples scoring 1, original parser -> fixed parser")
    for mode in ("normalforward", "forwardreverse"):
        n = t[mode, "n"]
        print(f"    {mode:15s} {t[mode, 'before']:7,} -> {t[mode, 'after']:7,} of {n:,}   ({t[mode, 'before'] / n:.1%} -> {t[mode, 'after'] / n:.1%});"
              f" differs from the workaround: fixed lower {t[mode, 'fixed rejects, workaround accepts']}, fixed higher {t[mode, 'fixed accepts, workaround rejects']}")
    ok &= t["normalforward", "before"] == t["normalforward", "after"]
    if diffs:
        print("    first differences from the workaround (op, problem, sample, mode, fixed, workaround):", diffs)
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()
