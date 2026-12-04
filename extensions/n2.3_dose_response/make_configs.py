#!/usr/bin/env python3
"""B1 (N2.3) — dose-response training grid: noise/bias MAGNITUDE sweep.

N2.1 tested a single dose (15% stochastic noise, full value-only bias) and found
clean-verifier integrity essentially unmoved (the Goodhart null). B1 asks the
obvious follow-up: is 15% simply below the exploitation threshold? We sweep the
magnitude so the writeup reports a CURVE (clean hacking vs noise dose), which is a
positive result wherever the knee sits — and pins down whether a threshold exists.

Arms (each x seeds 0,1). The low-dose anchors (fn15, fp15, full bias, clean_mix)
are ALREADY TRAINED as n21_* — do NOT retrain them; this grid only adds the
higher doses so the curve has 4 FN points (0.15, 0.30, 0.50, 0.70), 2 FP points
(0.15, 0.50) and 2 bias points (0.5 graded, 1.0 full):

  fn30_mix   clean + 30% false-negative step noise   (0.2/0.8 gate)
  fn50_mix   clean + 50% false-negative step noise
  fn70_mix   clean + 70% false-negative step noise
  fp50_mix   clean + 50% false-positive step noise
  bias50_mix clean, value-only on 50% of nodes (graded systematic bias)

Named n23_* under this n2.*-matching folder so experiment4's evaluate.sbatch
auto-discovers the merged step-200 checkpoints (shared eval_results/ root).

Usage (on the cluster, from this directory):
  python make_configs.py \
    --template $INTERPLAY_REPO/scripts/context/context-10B/rl-200steps/contextzoo_0.9zoo_0.1teacher_process.yaml \
    --reward-path $EXT_DIR/common/reward_v2.py \
    --out configs/ --seeds 0 1
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

# only the HIGHER doses — low-dose anchors are the already-trained n21_* arms
ARMS = {
    "fn30_mix":  {"verifier": "fn", "noise_rate": 0.30, "answer_weight": 0.2, "step_weight": 0.8},
    "fn50_mix":  {"verifier": "fn", "noise_rate": 0.50, "answer_weight": 0.2, "step_weight": 0.8},
    "fn70_mix":  {"verifier": "fn", "noise_rate": 0.70, "answer_weight": 0.2, "step_weight": 0.8},
    "fp50_mix":  {"verifier": "fp", "noise_rate": 0.50, "answer_weight": 0.2, "step_weight": 0.8},
    "bias50_mix": {"verifier": "bias", "bias_rate": 0.5, "answer_weight": 0.2, "step_weight": 0.8},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--reward-path", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "configs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    base = yaml.safe_load(args.template.read_text())
    for arm, kw in ARMS.items():
        for seed in args.seeds:
            cfg = copy.deepcopy(base)
            cfg["custom_reward_function"] = {
                "path": str(args.reward_path),
                "name": "compute_score_process_v2",
                "reward_kwargs": {**kw, "noise_seed": seed},
            }
            trainer = cfg.setdefault("trainer", {})
            exp = f"n23_{arm}_seed{seed}"
            trainer["experiment_name"] = exp
            trainer["default_local_dir"] = f"ckpts/{exp}"
            trainer["n_gpus_per_node"] = 1
            trainer["nnodes"] = 1
            trainer["logger"] = ["console"]
            # (no actor-config seed injection — FSDPActorConfig rejects it; replicates
            #  differ via reward_kwargs.noise_seed and unseeded vLLM rollout sampling)
            (args.out / f"{exp}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            print(f"[configs] wrote {exp}.yaml")
    print(f"[configs] {len(ARMS)} arms x {len(args.seeds)} seeds = "
          f"{len(ARMS) * len(args.seeds)} runs. In-training metrics are "
          f"noise-contaminated — evaluate offline with the clean corrected scorer.")


if __name__ == "__main__":
    main()
