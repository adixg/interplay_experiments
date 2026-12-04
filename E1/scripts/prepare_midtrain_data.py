#!/usr/bin/env python3
"""Build the E1 mid-training data mix from the authors' released train split.

The run gets `--short-frac` of its tokens from op 2-10 (equal share per op) and the rest from its own
op range (equal share per op):
  mix11-14_s0: 20% op 2-10 + 80% op 11-14   (the paper's mid-training mix)
Tokens are counted exactly as training sees them: compose_text(row) + EOS, with the model's tokenizer.
`--margin` extra tokens are added so packing never runs out before the last training step.

Rows are read in file order from the start of one shard per op (train/{op}/op{op}_shard{N}_1B.jsonl on
the Hugging Face dataset Interplay-LM-Reasoning/composition), streamed, so whole shards are not downloaded.
Per-op pools are cached in <out-dir>/pool/. The run's rows are then shuffled together with a fixed seed and
written to <out-dir>/<run>.jsonl.

Usage:
  python scripts/prepare_midtrain_data.py --model BASE_DIR --out-dir data/midtrain
"""
import argparse
import json
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.text_preprocess import compose_text  # noqa: E402

HF_URL = ("https://huggingface.co/datasets/Interplay-LM-Reasoning/composition/resolve/main/"
          "train/{op}/op{op}_shard{shard}_1B.jsonl")
SHORT_OPS = list(range(2, 11))
BATCH = 1000
T_START = time.time()


def log(msg):
    """Progress line with wall-clock time and minutes since start, flushed at once (readable under nohup / tee)."""
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T_START) / 60:5.1f} min] {msg}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Model dir whose tokenizer is used to count tokens")
    p.add_argument("--out-dir", default="data/midtrain")
    p.add_argument("--run", action="append", default=None, metavar="NAME=LO-HI",
                   help="Run name and its long op range. Default: mix11-14_s0=11-14")
    p.add_argument("--total-tokens", type=float, default=1e9, help="Training tokens per run (before margin)")
    p.add_argument("--short-frac", type=float, default=0.2, help="Share of tokens from op 2-10")
    p.add_argument("--margin", type=float, default=0.10, help="Extra tokens as a share of --total-tokens")
    p.add_argument("--cutoff-len", type=int, default=2048, help="Only used to report rows longer than a block")
    p.add_argument("--workers", type=int, default=8, help="Ops streamed in parallel")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shard", type=int, default=0,
                   help="Which shard of each op to read (0 = first)")
    return p.parse_args()


def parse_run(spec):
    name, rng = spec.split("=")
    lo, hi = map(int, rng.split("-"))
    return name, list(range(lo, hi + 1))


# ---------------------------------------------------------------- per-op pools

def build_pool(job):
    """Stream op's shard from the start until target_tokens; write rows + per-row token counts."""
    op, target_tokens, pool_dir, model_dir, shard = job
    rows_path, meta_path = pool_dir / f"op{op}.jsonl", pool_dir / f"op{op}.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("shard", 0) != shard:
            raise SystemExit(f"{meta_path} holds shard {meta.get('shard', 0)} rows, not shard {shard}; use another --out-dir")
        if meta["tokens"] >= target_tokens:
            log(f"op{op}: cached, {meta['tokens']:,} tokens available ({target_tokens:,} needed)")
            return meta
        log(f"op{op}: cache has {meta['tokens']:,} tokens, {target_tokens:,} needed; downloading again from the start")
    else:
        log(f"op{op}: not cached; downloading {target_tokens:,} tokens")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)

    t0 = time.time()
    next_report = 10_000_000
    tokens, n_rows, max_len = 0, 0, 0
    contexts = Counter()
    with requests.get(HF_URL.format(op=op, shard=shard), stream=True, timeout=60) as resp, open(rows_path, "w") as out:
        resp.raise_for_status()
        batch = []

        def flush(batch):
            nonlocal tokens, n_rows, max_len, next_report
            texts = [compose_text(r) + tok.eos_token for r in batch]
            lengths = [len(ids) for ids in tok(texts, add_special_tokens=False)["input_ids"]]
            for r, n in zip(batch, lengths):
                if tokens >= target_tokens:
                    return True
                out.write(json.dumps({"n_tokens": n, **r}, ensure_ascii=False) + "\n")
                tokens += n
                n_rows += 1
                max_len = max(max_len, n)
                contexts[(r["template"], r["mode"])] += 1
            if tokens >= next_report:
                log(f"op{op}: {tokens:,} / {target_tokens:,} tokens ({100 * tokens / target_tokens:.0f}%)")
                next_report += 10_000_000
            return tokens >= target_tokens

        for line in resp.iter_lines():
            if not line:
                continue
            r = json.loads(line)
            assert int(r["op"]) == op, f"unexpected op {r['op']} in op{op} shard"
            batch.append(r)
            if len(batch) == BATCH:
                if flush(batch):
                    break
                batch = []
        else:
            if batch:
                flush(batch)
    if tokens < target_tokens:
        raise SystemExit(f"op{op}: shard ended at {tokens:,} tokens, {target_tokens:,} needed")

    meta = {"op": op, "shard": shard, "rows": n_rows, "tokens": tokens, "max_row_tokens": max_len,
            "contexts": {f"{t}/{m}": c for (t, m), c in sorted(contexts.items())},
            "seconds": round(time.time() - t0, 1)}
    meta_path.write_text(json.dumps(meta, indent=2))
    log(f"op{op}: done, {n_rows:,} rows, {tokens:,} tokens ({meta['seconds']}s)")
    return meta


# ---------------------------------------------------------------- per-run mixes

def take_rows(pool_dir, op, target_tokens):
    """First rows of an op pool until target_tokens (a cached pool may hold more)."""
    lines, tokens = [], 0
    with open(pool_dir / f"op{op}.jsonl") as f:
        for line in f:
            if tokens >= target_tokens:
                break
            tokens += json.loads(line)["n_tokens"]
            lines.append(line)
    return lines, tokens


def main():
    args = parse_args()
    runs = [parse_run(s) for s in (args.run or ["mix11-14_s0=11-14"])]
    out_dir = Path(args.out_dir)
    pool_dir = out_dir / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)

    budget = args.total_tokens * (1 + args.margin)
    targets = {}  # run -> {op: tokens}
    for name, long_ops in runs:
        t = {op: int(budget * args.short_frac / len(SHORT_OPS)) for op in SHORT_OPS}
        t.update({op: int(budget * (1 - args.short_frac) / len(long_ops)) for op in long_ops})
        targets[name] = t
    pool_targets = {}
    for t in targets.values():
        for op, n in t.items():
            pool_targets[op] = max(pool_targets.get(op, 0), n)

    log(f"phase 1/2: checking {len(pool_targets)} op pools in {pool_dir} ({args.workers} workers); "
        f"only ops that are not cached are downloaded")
    jobs = [(op, n, pool_dir, args.model, args.shard) for op, n in sorted(pool_targets.items())]
    with Pool(args.workers) as pool:
        pool_meta = {m["op"]: m for m in pool.imap_unordered(build_pool, jobs)}
    log("phase 1/2 done: all op pools ready")

    for name, long_ops in runs:
        log(f"phase 2/2: assembling {name}")
        lines, by_op = [], {}
        for op, n in sorted(targets[name].items()):
            op_lines, op_tokens = take_rows(pool_dir, op, n)
            lines += op_lines
            by_op[op] = {"rows": len(op_lines), "tokens": op_tokens}
            log(f"  op{op:>2}: took {len(op_lines):,} rows, {op_tokens:,} tokens")
        log(f"  shuffling {len(lines):,} rows (seed {args.seed})")
        random.Random(args.seed).shuffle(lines)
        path, tmp = out_dir / f"{name}.jsonl", out_dir / f"{name}.jsonl.part"
        log(f"  writing {path}")
        with open(tmp, "w") as f:   # line by line: no second in-memory copy of the whole mix
            for i, line in enumerate(lines, 1):
                f.write(line)
                if i % 250_000 == 0:
                    log(f"    {i:,} / {len(lines):,} rows written")
        tmp.rename(path)
        log(f"  wrote {path} ({path.stat().st_size / 1e9:.2f} GB)")

        total = sum(v["tokens"] for v in by_op.values())
        short = sum(v["tokens"] for op, v in by_op.items() if op in SHORT_OPS)
        stats = {
            "run": name, "long_ops": long_ops, "rows": len(lines), "tokens": total,
            "short_token_share": short / total, "seed": args.seed,
            "rows_longer_than_block": sum(json.loads(l)["n_tokens"] > args.cutoff_len for l in lines),
            "max_row_tokens": max(pool_meta[op]["max_row_tokens"] for op in by_op),
            "by_op": {str(op): v for op, v in by_op.items()},
        }
        (out_dir / f"{name}.json").write_text(json.dumps(stats, indent=2))
        log("done")
        print(f"\n{name}: {len(lines):,} rows, {total:,} tokens, op 2-10 share {short / total:.3f}, "
              f"rows > {args.cutoff_len} tokens: {stats['rows_longer_than_block']}")
        for op, v in by_op.items():
            ctx = pool_meta[op]["contexts"]
            print(f"  op{op:>2}: {v['rows']:>9,} rows {v['tokens']:>13,} tokens | contexts/modes "
                  f"{min(ctx.values()) / sum(ctx.values()):.3f}-{max(ctx.values()) / sum(ctx.values()):.3f} of pool")


if __name__ == "__main__":
    main()
