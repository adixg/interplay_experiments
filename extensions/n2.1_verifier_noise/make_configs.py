#!/usr/bin/env python3
"""N2.1 — Generate verl training configs for the verifier-noise grid.

Reads the released 0.2/0.8 yaml as the template and emits one config per
(arm x seed) with only the reward function and run bookkeeping changed. Arms
(DESIGN.md, post-debate):

  released_mix   artifact-noisy verifier, gated 0.2/0.8   (= released ckpt; FREE,
                 no training needed — included for completeness via --emit-released)
  clean_mix      corrected verifier, gated 0.2/0.8
  clean_strict   corrected verifier, strict gate
  fn15_mix       clean + 15% false-negative step noise
  fp15_mix       clean + 15% false-positive step noise
  bias_mix       clean but value-only verifier (systematic, exploitable)
  atten_mix      clean, step_weight scaled down to match fn15's E[step component]
                 (run calibrate_attenuation.py first; pass --atten-scale)

Usage (on the cluster, from this directory):
  python make_configs.py \
    --template $INTERPLAY_REPO/scripts/context/context-10B/rl-200steps/contextzoo_0.9zoo_0.1teacher_process.yaml \
    --reward-path $EXT_DIR/common/reward_v2.py \
    --out configs/ --seeds 0 1 [--atten-scale 0.87]
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

ARMS = {
    "clean_mix":   {"verifier": "clean", "answer_weight": 0.2, "step_weight": 0.8},
    "clean_strict": {"verifier": "clean", "answer_weight": 1.0, "step_weight": 0.0,
                     "zero_on_process_mismatch": True},
    "fn15_mix":    {"verifier": "fn", "noise_rate": 0.15,
                    "answer_weight": 0.2, "step_weight": 0.8},
    "fp15_mix":    {"verifier": "fp", "noise_rate": 0.15,
                    "answer_weight": 0.2, "step_weight": 0.8},
    "bias_mix":    {"verifier": "bias", "answer_weight": 0.2, "step_weight": 0.8},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--reward-path", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "configs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--atten-scale", type=float, default=None,
                    help="step_weight multiplier for the attenuation-control arm "
                         "(from calibrate_attenuation.py)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    base = yaml.safe_load(args.template.read_text())
    arms = dict(ARMS)
    if args.atten_scale is not None:
        arms["atten_mix"] = {"verifier": "clean", "answer_weight": 0.2,
                             "step_weight": round(0.8 * args.atten_scale, 4)}

    for arm, kw in arms.items():
        for seed in args.seeds:
            cfg = copy.deepcopy(base)
            cfg["custom_reward_function"] = {
                "path": str(args.reward_path),
                "name": "compute_score_process_v2",
                "reward_kwargs": {**kw, "noise_seed": seed},
            }
            trainer = cfg.setdefault("trainer", {})
            exp = f"n21_{arm}_seed{seed}"
            trainer["experiment_name"] = exp
            trainer["default_local_dir"] = f"ckpts/{exp}"
            trainer["n_gpus_per_node"] = 1  # this job allocates 1 H100
            trainer["nnodes"] = 1
            trainer["logger"] = ["console"]  # no W&B creds on the cluster
            # NOTE: no seed is injected into actor config — FSDPActorConfig accepts
            # neither `seed` nor `data_loader_seed` (that one is Megatron-only).
            # Replicates differ via reward_kwargs.noise_seed (noise arms) and
            # unseeded vLLM rollout sampling (all arms).
            (args.out / f"{exp}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            print(f"[configs] wrote {exp}.yaml")
    print(f"[configs] NOTE: in-training val metrics use the (possibly noisy) "
          f"training verifier — never report them; evaluate offline.")


if __name__ == "__main__":
    main()
