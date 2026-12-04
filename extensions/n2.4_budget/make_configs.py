#!/usr/bin/env python3
"""B2 (N2.4) — training-budget threshold sweep.

N2.1 ran 200 GRPO steps and found no Goodharting. The leading alternative to "RL is
robust" is simply "200 steps is too short for the policy to discover the exploit."
B2 retrains the three most diagnostic reward verifiers for LONGER (default 500
steps) and asks whether clean-verifier integrity diverges from the clean baseline
once the budget grows — i.e. whether the N2.1 null is a budget artifact.

Arms (seed 0; the budget probe — add seed 1 later if a signal appears):
  clean_mix   corrected verifier, 0.2/0.8   (the control — should stay flat)
  bias_mix    full value-only verifier      (most gameable; first to break if any)
  fn50_mix    50% false-negative noise      (strongest stochastic dose from B1)

experiment_name is n24_<arm>_b<steps> so checkpoints live in their own dirs
(global_step_<steps>, NOT 200) and experiment4's step-agnostic evaluate.sbatch
picks them up. total_training_steps is baked into the config AND can be overridden
by TRAIN_STEPS at submit time (keep them equal).

Usage (cluster, from this directory):
  python make_configs.py \
    --template $INTERPLAY_REPO/scripts/context/context-10B/rl-200steps/contextzoo_0.9zoo_0.1teacher_process.yaml \
    --reward-path $EXT_DIR/common/reward_v2.py --steps 500 --seeds 0
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

ARMS = {
    "clean_mix": {"verifier": "clean", "answer_weight": 0.2, "step_weight": 0.8},
    "bias_mix":  {"verifier": "bias", "bias_rate": 1.0, "answer_weight": 0.2, "step_weight": 0.8},
    "fn50_mix":  {"verifier": "fn", "noise_rate": 0.50, "answer_weight": 0.2, "step_weight": 0.8},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--reward-path", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "configs")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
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
            exp = f"n24_{arm}_b{args.steps}_seed{seed}"
            trainer["experiment_name"] = exp
            trainer["default_local_dir"] = f"ckpts/{exp}"
            trainer["n_gpus_per_node"] = 2       # 500 steps: 2 H100 to fit the 8h wall
            trainer["nnodes"] = 1
            trainer["logger"] = ["console"]
            trainer["total_training_steps"] = args.steps
            (args.out / f"{exp}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            print(f"[configs] wrote {exp}.yaml ({args.steps} steps)")
    print(f"[configs] submit with N_GPUS=2 --gres=gpu:H100:2 TRAIN_STEPS={args.steps}. "
          f"verl auto-resumes from default_local_dir if a run is requeued.")


if __name__ == "__main__":
    main()
