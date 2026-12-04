"""Verifier audit: does renaming the variables of a correct reference solution change its score?

Reproduces the headline count: the released parser accepts 817 of the 1,832 solve-for-x
reference solutions after consistent renaming; the corrected parser accepts all 1,832.

Usage:
  python validate_scorer.py --released <authors repo>/utils/solution_dependency_graph.py \
      --corrected solution_dependency_graph.py --data <dir with composition val op*-200.jsonl>
"""
import argparse
import collections
import glob
import importlib.util
import json
import random
import re
import sys

LETTER = re.compile(r"(?<![A-Za-z])[A-Za-z](?![A-Za-z])")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def rename(sol, rng, define_re):
    """Consistently rename every standalone letter outside the quantity names."""
    used = sorted(set(LETTER.findall(sol)))
    pool = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
    rng.shuffle(pool)
    mapping = {u: pool[i] for i, u in enumerate(used)}
    out, pos = [], 0
    for d in define_re.finditer(sol):
        out.append(LETTER.sub(lambda x: mapping[x.group(0)], sol[pos:d.start(1)]))
        out.append(sol[d.start(1):d.end(1)])  # quantity name untouched
        pos = d.end(1)
    out.append(LETTER.sub(lambda x: mapping[x.group(0)], sol[pos:]))
    return "".join(out)


def accepted(module, gold_text, pred_text):
    parser = module.SolutionParser()
    gold = parser.build_graph(parser.parse(gold_text))
    pred = parser.build_graph(parser.parse(pred_text))
    r = gold.compare(pred)
    return not (r["missing_in_pred"] or r["dependency_mismatches"] or r["value_mismatches"] or r["answer_mismatch"] is not None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--released", required=True)
    ap.add_argument("--corrected", required=True)
    ap.add_argument("--data", required=True, help="folder with composition val op*-200.jsonl")
    args = ap.parse_args()
    released, corrected = load("released", args.released), load("corrected", args.corrected)
    files = sorted(glob.glob(f"{args.data}/op*.jsonl"))
    rows = [json.loads(line) for f in files for line in open(f)]

    # 1) renaming test (seed 0)
    rng = random.Random(0)
    c = collections.Counter()
    for r in rows:
        kind = "forward" if r["mode"] == "normalforward" else "solve-for-x"
        ren = rename(r["solution"], rng, released.DEFINE_RE)
        c[kind, "n"] += 1
        c[kind, "released"] += accepted(released, r["solution"], ren)
        c[kind, "corrected"] += accepted(corrected, r["solution"], ren)
    print(f"{len(files)} files, {len(rows)} reference solutions")
    for kind in ("forward", "solve-for-x"):
        print(f"renamed {kind:12s} n={c[kind, 'n']:5d}  released accepts {c[kind, 'released']:5d}  corrected accepts {c[kind, 'corrected']:5d}")

    # 2) corrupted references must be rejected by the corrected parser (seed 1)
    rng = random.Random(1)
    bad = collections.Counter()
    for r in rows:
        sol = r["solution"]
        steps = list(re.finditer(r"so ([A-Za-z]) = (\d+)\.", sol))
        if steps:
            t = rng.choice(steps)
            bad["wrong value", accepted(corrected, sol, sol[:t.start(2)] + str(int(t.group(2)) + 1) + sol[t.end(2):])] += 1
        d = list(corrected.DEFINE_RE.finditer(sol))
        if len(d) > 2:
            bad["missing step", accepted(corrected, sol, sol[:d[1].start()] + sol[d[2].start():])] += 1
        wrong = re.sub(r"Answer: (\d+)", lambda x: f"Answer: {int(x.group(1)) + 1}", sol)
        bad["wrong answer", accepted(corrected, sol, wrong)] += 1
    total = sum(v for k, v in bad.items())
    print(f"corrupted references: {total}, wrongly accepted by the corrected parser: {sum(v for k, v in bad.items() if k[1])}")


if __name__ == "__main__":
    main()
