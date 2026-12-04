#!/usr/bin/env python3
"""Mid-training: continue next-token pre-training of the base model on a prepared data mix.

Follows the authors' LLaMA-Factory `stage: pt` mid-training recipe
(scripts/composition/op-difficulty-10B/pt-diff2_10-.../id2-10_0.2easy_0.3medium_0.5hard_cpt11-14_plus.yaml):
  * text = compose_text(row) + EOS, loss on every token (padding excluded),
  * FFD packing into 2,048-token blocks, applied to groups of 1,000 examples,
  * AdamW, lr 1e-4, weight decay 0.1, grad clip 1.0, 15% warmup, cosine decay to min lr 3e-5, bf16,
  * 512K tokens per step (256 blocks x 2,048).

By default the lr schedule spans exactly `--total-steps`. Set `--schedule-steps` larger to reproduce a
snapshot taken partway through a longer run (the authors' released checkpoints are such snapshots).

Two phases:
  1. pack: tokenize + pack the data file into a uint16 array of blocks (cached; `--pack-only` stops here),
  2. train: HF Trainer on the packed blocks; checkpoints are saved in HF format (loadable by vLLM).

Usage:
  python scripts/midtrain.py --model BASE_DIR --data A.jsonl --output-dir OUT --pack-only
  torchrun --nproc_per_node 2 scripts/midtrain.py --model BASE_DIR --data A.jsonl --output-dir OUT
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.packing import pack_and_pad_to_cutoff  # noqa: E402
from utils.text_preprocess import compose_text  # noqa: E402

GROUP_SIZE = 1000  # LLaMA-Factory preprocessing_batch_size: packing is done within groups of this size


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Starting checkpoint (HF format), e.g. the base model dir")
    p.add_argument("--data", required=True, help="JSONL with problem/question/solution rows, already shuffled")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--packed-cache", default=None, help="Packed blocks .npy (default: <output-dir>/packed_blocks.npy)")
    p.add_argument("--pack-only", action="store_true", help="Only build the packed cache, then exit")
    p.add_argument("--pack-workers", type=int, default=16)
    p.add_argument("--cutoff-len", type=int, default=2048)
    p.add_argument("--total-steps", type=int, default=1907, help="Optimizer steps to run (1B tokens = 1907 steps)")
    p.add_argument("--schedule-steps", type=int, default=None, help="Length of the lr schedule (default: total-steps)")
    p.add_argument("--global-batch-blocks", type=int, default=256, help="Blocks per optimizer step (256 x 2048 = 512K tokens)")
    p.add_argument("--per-device-batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.15)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--save-steps", type=int, default=191, help="Checkpoint interval (~10%% of 1907)")
    p.add_argument("--save-optimizer", action="store_true",
                   help="Also save optimizer and scheduler state in checkpoints (~3x larger; only needed to resume a run)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------- packing

_tokenizer = None


def _init_worker(model_dir):
    global _tokenizer
    from transformers import AutoTokenizer
    _tokenizer = AutoTokenizer.from_pretrained(model_dir)


def _pack_group(args):
    rows, cutoff_len = args
    texts = [compose_text(r) + _tokenizer.eos_token for r in rows]
    tokens = _tokenizer(texts, add_special_tokens=False, truncation=False, padding=False,
                        return_attention_mask=False)["input_ids"]
    packed = pack_and_pad_to_cutoff(_tokenizer, cutoff_len, tokens)
    ops = [int(r["op"]) for r in rows]
    return packed["input_ids"], [len(t) for t in tokens], ops


def iter_groups(path, cutoff_len):
    group = []
    with open(path) as f:
        for line in f:
            group.append(json.loads(line))
            if len(group) == GROUP_SIZE:
                yield group, cutoff_len
                group = []
    if group:
        yield group, cutoff_len


def build_packed_cache(args, cache_path, n_blocks):
    """Pack the data file in order until n_blocks blocks are filled; write them to a uint16 .npy."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id
    assert len(tok) <= np.iinfo(np.uint16).max, "vocab does not fit in uint16"

    tmp_path = cache_path.with_suffix(".tmp.npy")
    out = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.uint16, shape=(n_blocks, args.cutoff_len))
    filled, docs, doc_tokens, tokens_by_op = 0, 0, 0, {}
    t0 = time.time()
    stop = False

    def feed():
        # stop handing out groups once enough blocks are filled; terminating the pool while it is still
        # pulling from a long generator can deadlock
        for group in iter_groups(args.data, args.cutoff_len):
            if stop:
                return
            yield group

    with Pool(args.pack_workers, initializer=_init_worker, initargs=(args.model,)) as pool:
        for blocks, lengths, ops in pool.imap(_pack_group, feed(), chunksize=4):
            take = min(len(blocks), n_blocks - filled)
            out[filled:filled + take] = np.asarray(blocks[:take], dtype=np.uint16)
            filled += take
            docs += len(lengths)
            doc_tokens += sum(lengths)
            for op, n in zip(ops, lengths):
                tokens_by_op[op] = tokens_by_op.get(op, 0) + n
            if filled >= n_blocks:
                stop = True
                break
            if docs % (100 * GROUP_SIZE) == 0:
                print(f"  packed {filled:,}/{n_blocks:,} blocks from {docs:,} docs ({time.time() - t0:.0f}s)", flush=True)
    print(f"  packed {filled:,}/{n_blocks:,} blocks from {docs:,} docs ({time.time() - t0:.0f}s); writing the cache", flush=True)
    if filled < n_blocks:
        raise SystemExit(f"data ran out: {filled:,} blocks packed, {n_blocks:,} needed; prepare more data")
    out.flush()
    del out
    tmp_path.rename(cache_path)

    # the last group may be cut, so doc/token counts are approximate in the final group only
    real_tokens = int((np.load(cache_path, mmap_mode="r") != pad_id).sum())
    total = n_blocks * args.cutoff_len
    meta = {
        "data": str(args.data), "blocks": n_blocks, "cutoff_len": args.cutoff_len,
        "real_tokens": real_tokens, "pad_fraction": 1 - real_tokens / total,
        "docs_read": docs, "doc_tokens_read": doc_tokens,
        "tokens_read_by_op": {str(k): v for k, v in sorted(tokens_by_op.items())},
        "seconds": round(time.time() - t0, 1),
    }
    cache_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


# ---------------------------------------------------------------- training

class PackedBlocks:
    """Torch-style dataset over the packed uint16 blocks (memory-mapped)."""

    def __init__(self, path, pad_id):
        self.blocks = np.load(path, mmap_mode="r")
        self.pad_id = pad_id

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, i):
        ids = self.blocks[i].astype(np.int64)
        return {"input_ids": ids.tolist(), "attention_mask": (ids != self.pad_id).astype(np.int64).tolist()}


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.packed_cache) if args.packed_cache else out_dir / "packed_blocks.npy"
    n_blocks = args.total_steps * args.global_batch_blocks

    if args.pack_only:
        if cache_path.exists():
            print(f"packed cache already exists: {cache_path}")
        else:
            build_packed_cache(args, cache_path, n_blocks)
        return

    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer,
                              TrainingArguments)
    from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup

    world = int(os.environ.get("WORLD_SIZE", 1))
    per_step = args.per_device_batch * world
    assert args.global_batch_blocks % per_step == 0, "global batch must be a multiple of per-device batch x GPUs"
    grad_accum = args.global_batch_blocks // per_step
    schedule_steps = args.schedule_steps or args.total_steps

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=grad_accum,
        max_steps=args.total_steps,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        save_steps=args.save_steps,
        save_only_model=not args.save_optimizer,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=4,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        ddp_timeout=180000000,
    )

    with training_args.main_process_first(desc="packing"):
        if not cache_path.exists():
            build_packed_cache(args, cache_path, n_blocks)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dataset = PackedBlocks(cache_path, tokenizer.pad_token_id)
    assert len(dataset) >= n_blocks, f"cache has {len(dataset):,} blocks, run needs {n_blocks:,}"

    # fp32 master weights + bf16 autocast, as LLaMA-Factory does for full fine-tuning
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, attn_implementation="sdpa")

    class MidTrainer(Trainer):
        def create_scheduler(self, num_training_steps, optimizer=None):
            if self.lr_scheduler is None:
                self.lr_scheduler = get_cosine_with_min_lr_schedule_with_warmup(
                    optimizer if optimizer is not None else self.optimizer,
                    num_warmup_steps=math.ceil(args.warmup_ratio * schedule_steps),
                    num_training_steps=schedule_steps,
                    min_lr=args.min_lr,
                )
            return self.lr_scheduler

    trainer = MidTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),  # labels = ids, pad -> -100
        processing_class=tokenizer,
    )
    if training_args.process_index == 0:
        print(f"blocks {len(dataset):,} | GPUs {world} | per-device {args.per_device_batch} | grad accum {grad_accum} | "
              f"steps {args.total_steps} | lr schedule over {schedule_steps} steps "
              f"(warmup {math.ceil(args.warmup_ratio * schedule_steps)})", flush=True)
    trainer.train()
    trainer.save_model(str(out_dir / "final"))
    if training_args.process_index == 0:
        (out_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2))


if __name__ == "__main__":
    main()
