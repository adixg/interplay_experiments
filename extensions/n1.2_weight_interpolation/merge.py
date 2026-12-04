#!/usr/bin/env python3
"""N1.2 — Build interpolated/extrapolated checkpoints along reward-design
directions in weight space ("integrity arithmetic").

theta(alpha) = theta_A + alpha * (theta_B - theta_A), merged in fp32.
Two independent lines defeat the single-seed confound:
  line "strict":  A = outcome, B = strict
  line "mix":     A = outcome, B = mix_0.2_0.8
alpha in {0.25, 0.5, 0.75, 1.25, 1.5} (0 and 1 are the released endpoints — their
E4 generations are reused, no re-eval needed).

Safety checks (design review): identical tensor key sets; endpoint reconstruction
(alpha=0/1 merges match the sources bitwise within 1e-6 after the fp32 round-trip);
config/tokenizer copied from the A endpoint.

Usage (on the cluster, CPU is fine; ~1 min per merge):
  python merge.py --models-root $MODELS_DIR --out merged/
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

PARENT = "idzoo_0.999zoo_0.001teacher"
ENDPOINTS = {
    "outcome": f"{PARENT}/rl/contextzoo_0.9zoo_0.1teacher",
    "strict": f"{PARENT}/rl/contextzoo_0.9zoo_0.1teacher_process_strict",
    "mix_0.2_0.8": f"{PARENT}/rl/contextzoo_0.9zoo_0.1teacher_process",
}
LINES = {"strict": ("outcome", "strict"), "mix": ("outcome", "mix_0.2_0.8")}
ALPHAS = [0.25, 0.5, 0.75, 1.25, 1.5]


def load_sd(folder: Path) -> dict:
    sd = load_file(folder / "model.safetensors")
    return {k: v.to(torch.float32) for k, v in sd.items()}


def merge(a: dict, b: dict, alpha: float) -> dict:
    assert set(a) == set(b), (
        f"tensor key sets differ: only-in-A={set(a)-set(b)}, only-in-B={set(b)-set(a)}")
    out = {}
    for k in a:
        assert a[k].shape == b[k].shape, f"shape mismatch at {k}"
        out[k] = a[k] + alpha * (b[k] - a[k])
    return out


def save_model(src_folder: Path, sd: dict, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in src_folder.iterdir():
        if f.name != "model.safetensors" and f.is_file():
            shutil.copy2(f, dst / f.name)
    save_file({k: v.contiguous() for k, v in sd.items()}, dst / "model.safetensors")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "merged")
    args = ap.parse_args()

    sds = {name: load_sd(args.models_root / sub) for name, sub in ENDPOINTS.items()}
    manifest = []

    # endpoint reconstruction check
    for line, (a_name, b_name) in LINES.items():
        for alpha, ref in ((0.0, a_name), (1.0, b_name)):
            m = merge(sds[a_name], sds[b_name], alpha)
            delta = max((m[k] - sds[ref][k]).abs().max().item() for k in m)
            assert delta < 1e-6, f"endpoint check failed line={line} alpha={alpha}: {delta}"
        print(f"[merge] line '{line}': endpoint reconstruction OK")

    for line, (a_name, b_name) in LINES.items():
        for alpha in ALPHAS:
            name = f"{line}_alpha{alpha}"
            dst = args.out / name
            if (dst / "model.safetensors").exists():
                print(f"[merge] {name} exists — skip")
            else:
                save_model(args.models_root / ENDPOINTS[a_name],
                           merge(sds[a_name], sds[b_name], alpha), dst)
                print(f"[merge] wrote {name}")
            manifest.append({"name": name, "line": line, "alpha": alpha,
                             "A": a_name, "B": b_name})
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[merge] {len(manifest)} models under {args.out}")


if __name__ == "__main__":
    main()
