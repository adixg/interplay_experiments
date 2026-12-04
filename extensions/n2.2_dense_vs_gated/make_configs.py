#!/usr/bin/env python3
"""N2.2 — Generate verl configs: dense vs gated process rewards.

Discovery D1 (design review): the released "mixed" rewards are ANSWER-GATED —
`R = 1[answer]·(α + (1-α)·R_pv)`. The paper's literal Eq. 3 (ungated mix) was never
trained. Arms (all on the clean corrected verifier, 2 seeds each):

  ungated_eq3    0.2·R_out + 0.8·R_pv, NO answer gate  (the paper's stated design!)
  dense_only     R = R_pv alone (pure dense process signal)
  gated_mix      0.2/0.8 WITH the gate (clean-verifier replica of the released arm;
                 shared with N2.1's clean_mix — reuse that run, flag --emit-gated to
                 generate anyway)
Free comparisons: the released gated 0.2/0.8 and strict checkpoints.

Hypothesis under test (from E4 + N0.7): gating causes the missing-step pathology;
dense ungated signal should produce longer, more complete traces. Log solution
length/step-count dynamics during training (verl logs response length natively).

Usage mirrors n2.1/make_configs.py:
  python make_configs.py --template <released process yaml> \
      --reward-path $EXT_DIR/common/reward_v2.py --out configs/ --seeds 0 1
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

ARMS = {
    "ungated_eq3": {"verifier": "clean", "answer_weight": 0.2, "step_weight": 0.8,
                    "answer_gate": False},
    "dense_only":  {"verifier": "clean", "answer_weight": 0.0, "step_weight": 1.0,
                    "answer_gate": False},
}
GATED = {"gated_mix": {"verifier": "clean", "answer_weight": 0.2,
                       "step_weight": 0.8, "answer_gate": True}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--reward-path", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "configs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--emit-gated", action="store_true",
                    help="also emit the gated clean arm (else reuse n2.1 clean_mix)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    base = yaml.safe_load(args.template.read_text())
    arms = {**ARMS, **(GATED if args.emit_gated else {})}
    for arm, kw in arms.items():
        for seed in args.seeds:
            cfg = copy.deepcopy(base)
            cfg["custom_reward_function"] = {
                "path": str(args.reward_path),
                "name": "compute_score_process_v2",
                "reward_kwargs": {**kw, "noise_seed": seed},
            }
            exp = f"n22_{arm}_seed{seed}"
            cfg.setdefault("trainer", {})["experiment_name"] = exp
            cfg["trainer"]["default_local_dir"] = f"ckpts/{exp}"
            cfg["trainer"]["n_gpus_per_node"] = 1  # this job allocates 1 H100
            cfg["trainer"]["nnodes"] = 1
            cfg["trainer"]["logger"] = ["console"]  # no W&B creds on the cluster
            (args.out / f"{exp}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            print(f"[configs] wrote {exp}.yaml")


if __name__ == "__main__":
    main()
