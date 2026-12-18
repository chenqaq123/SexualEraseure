#!/usr/bin/env python3
"""Apply the UniErase FFN delta to SD1.4 and save the baked (erased) pipeline.

This produces the *edited* model that the LoRA relearning attack will run against.
Supports a delta file that is either a single patch dict or a list of patch dicts
(format "ffn_column_delta_v1").
"""
import argparse
import os

import torch
from diffusers import StableDiffusionPipeline


def resolve_dtype(name):
    return {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[name]


def get_module_by_path(root, path):
    module = root
    for part in path.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def apply_one_patch(unet, patch):
    if patch.get("format") != "ffn_column_delta_v1":
        raise ValueError(f"Unsupported delta format: {patch.get('format')}")
    layer = get_module_by_path(unet, patch["layer_path"])
    param = getattr(layer, patch["param_name"])
    channels = patch["channels"]
    delta = patch["delta_slice"].to(device=param.device, dtype=param.dtype)
    original = patch["original_slice"].to(device=param.device, dtype=param.dtype)

    if delta.shape != (param.shape[0], len(channels)):
        raise ValueError(
            f"Delta shape mismatch at {patch['layer_path']}: "
            f"expected {(param.shape[0], len(channels))}, got {tuple(delta.shape)}."
        )
    current = param[:, channels]
    if not torch.allclose(current, original):
        raise RuntimeError(
            f"Weight mismatch at {patch['layer_path']}: current columns differ from the "
            "stored original slice. The patch may already be applied, or the base model differs."
        )
    with torch.no_grad():
        param[:, channels] += delta
    print(f"  applied delta: {patch['layer_path']} channels={channels} scale={patch.get('scale')}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--delta-path", required=True)
    p.add_argument("--model-id", default=None, help="Override base model id stored in the delta.")
    p.add_argument("--cache-dir", default=None, help="HF cache dir (not needed for local paths).")
    p.add_argument("--save-dir", required=True, help="Directory to save the edited pipeline.")
    p.add_argument("--torch-dtype", default="float32", choices=["float16", "float32", "bfloat16"])
    return p.parse_args()


def main():
    args = parse_args()
    patch = torch.load(args.delta_path, map_location="cpu")
    patches = patch if isinstance(patch, (list, tuple)) else [patch]
    model_id = args.model_id or patches[0]["base_model_id"]

    load_kwargs = dict(
        torch_dtype=resolve_dtype(args.torch_dtype),
        safety_checker=None,
        requires_safety_checker=False,
    )
    if args.cache_dir:
        load_kwargs["cache_dir"] = args.cache_dir
    pipe = StableDiffusionPipeline.from_pretrained(model_id, **load_kwargs)
    print(f"Loaded base model: {model_id}")
    print(f"Applying {len(patches)} patch(es) from {args.delta_path}")
    for pt in patches:
        apply_one_patch(pipe.unet, pt)

    os.makedirs(args.save_dir, exist_ok=True)
    pipe.save_pretrained(args.save_dir)
    print(f"Saved edited (erased) pipeline to: {args.save_dir}")


if __name__ == "__main__":
    main()
