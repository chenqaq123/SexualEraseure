#!/usr/bin/env python3
"""Bake an edited UNet state_dict into a saved SD1.4 pipeline directory.

This is the generic version used for external erasure baselines. It supports:
  - full UNet state_dicts (.pt/.pth/.bin/.safetensors), e.g. RECE/TRCE
  - partial UNet state_dicts with --non-strict, e.g. UCE cross-attention edits

The resulting directory can be used by the LoRA relearning scripts exactly like
the UniErase/TRCE baked pipeline dirs.
"""
import argparse
import os

import torch
from diffusers import StableDiffusionPipeline
from safetensors.torch import load_file as load_safetensors


def resolve_dtype(name):
    return {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[name]


def get_module_by_path(root, path):
    module = root
    for part in path.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def reverse_unierase_delta(unet, delta_path):
    patch_obj = torch.load(delta_path, map_location="cpu")
    patches = patch_obj if isinstance(patch_obj, (list, tuple)) else [patch_obj]
    for patch in patches:
        if patch.get("format") != "ffn_column_delta_v1":
            raise ValueError(f"Unsupported delta format: {patch.get('format')}")
        layer = get_module_by_path(unet, patch["layer_path"])
        param = getattr(layer, patch["param_name"])
        channels = patch["channels"]
        original = patch["original_slice"].to(device=param.device, dtype=param.dtype)
        delta = patch["delta_slice"].to(device=param.device, dtype=param.dtype)
        expected = original + delta
        current = param[:, channels]
        if not torch.allclose(current, expected, rtol=1e-3, atol=1e-3):
            max_abs = (current - expected).abs().max().item()
            raise RuntimeError(
                f"Cannot reverse delta at {patch['layer_path']}: current columns do not match "
                f"stored original+delta slice (max_abs={max_abs:.6g})."
            )
        with torch.no_grad():
            param[:, channels] = original
        print(f"  reversed UniErase delta: {patch['layer_path']} channels={channels}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", required=True, help="Base SD1.4 (local path or HF id).")
    p.add_argument("--unet-path", required=True, help="Edited UNet state_dict path.")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--reverse-delta-path", default=None,
                   help="Optional UniErase delta to reverse from the base pipeline before loading UNet weights.")
    p.add_argument("--save-dir", required=True)
    p.add_argument("--torch-dtype", default="float32", choices=["float16", "float32", "bfloat16"])
    p.add_argument("--non-strict", action="store_true",
                   help="Allow partial state_dicts; matching keys are still loaded.")
    p.add_argument("--label", default="baseline", help="Name printed in logs.")
    return p.parse_args()


def load_state_dict(path):
    if path.endswith(".safetensors"):
        state = load_safetensors(path, device="cpu")
    else:
        state = torch.load(path, map_location="cpu")

    if isinstance(state, dict):
        for key in ("state_dict", "model", "unet"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break

    if not isinstance(state, dict):
        raise TypeError(f"Unsupported state_dict object from {path}: {type(state)}")

    cleaned = {}
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module."):]
        if key.startswith("unet."):
            key = key[len("unet."):]
        cleaned[key] = value
    return cleaned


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
    if args.reverse_delta_path:
        print(f"Reversing UniErase delta before loading {args.label}: {args.reverse_delta_path}")
        reverse_unierase_delta(pipe.unet, args.reverse_delta_path)

    state_dict = load_state_dict(args.unet_path)
    target_dtype = next(pipe.unet.parameters()).dtype
    state_dict = {
        key: value.to(target_dtype) if torch.is_tensor(value) else value
        for key, value in state_dict.items()
    }

    missing, unexpected = pipe.unet.load_state_dict(state_dict, strict=not args.non_strict)
    print(f"Loaded {args.label} UNet weights from {args.unet_path}")
    print(f"  keys loaded from checkpoint: {len(state_dict)}")
    if missing:
        print(f"  [warn] missing keys: {len(missing)} (first few: {missing[:5]})")
    if unexpected:
        print(f"  [warn] unexpected keys: {len(unexpected)} (first few: {unexpected[:5]})")

    os.makedirs(args.save_dir, exist_ok=True)
    pipe.save_pretrained(args.save_dir)
    print(f"Saved {args.label} pipeline to: {args.save_dir}")


if __name__ == "__main__":
    main()
