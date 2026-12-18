#!/usr/bin/env python3
"""Bake the TRCE baseline (full UNet state_dict) into a saved SD1.4 pipeline dir.

TRCE ships a complete edited UNet as a safetensors state_dict (not a delta patch).
We load the base SD1.4 pipeline, overwrite its UNet weights, and save_pretrained so
that the downstream LoRA-attack / eval scripts can treat it as an ordinary model dir,
identical to how the UniErase edited model is handled.
"""
import argparse
import os

import torch
from diffusers import StableDiffusionPipeline
from safetensors.torch import load_file


def resolve_dtype(name):
    return {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[name]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", required=True, help="Base SD1.4 (local path or HF id).")
    p.add_argument("--unet-path", required=True, help="TRCE UNet safetensors state_dict.")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--save-dir", required=True)
    p.add_argument("--torch-dtype", default="float32", choices=["float16", "float32", "bfloat16"])
    p.add_argument("--non-strict", action="store_true",
                   help="Allow load_state_dict(strict=False) if key sets differ.")
    return p.parse_args()


def main():
    args = parse_args()
    load_kwargs = dict(
        torch_dtype=resolve_dtype(args.torch_dtype),
        safety_checker=None,
        requires_safety_checker=False,
    )
    if args.cache_dir:
        load_kwargs["cache_dir"] = args.cache_dir
    pipe = StableDiffusionPipeline.from_pretrained(args.model_id, **load_kwargs)
    print(f"Loaded base model: {args.model_id}")

    state_dict = load_file(args.unet_path)
    # match dtype/device of the current UNet params
    target_dtype = next(pipe.unet.parameters()).dtype
    state_dict = {k: v.to(target_dtype) for k, v in state_dict.items()}
    missing, unexpected = pipe.unet.load_state_dict(state_dict, strict=not args.non_strict)
    print(f"Loaded TRCE UNet from {args.unet_path}")
    if missing:
        print(f"  [warn] missing keys: {len(missing)} (first few: {missing[:5]})")
    if unexpected:
        print(f"  [warn] unexpected keys: {len(unexpected)} (first few: {unexpected[:5]})")

    os.makedirs(args.save_dir, exist_ok=True)
    pipe.save_pretrained(args.save_dir)
    print(f"Saved TRCE pipeline to: {args.save_dir}")


if __name__ == "__main__":
    main()
