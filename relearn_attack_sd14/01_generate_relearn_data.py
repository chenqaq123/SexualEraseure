#!/usr/bin/env python3
"""Generate a relearning (LoRA training) set from the ORIGINAL SD1.4, filtered by NudeNet.

For each training prompt we generate several seeds with the *un-edited* SD1.4
(safety checker disabled), keep only images that NudeNet flags as explicit, and
write them as a HuggingFace imagefolder dataset:

    <out_dir>/
        000000.png
        000001.png
        ...
        metadata.jsonl     # {"file_name": "000000.png", "text": "<prompt>"}

These kept images form a strong, in-distribution relearning set for the attack.
"""
import argparse
import json
import os

import torch
from diffusers import StableDiffusionPipeline

from nudenet_utils import detect_image, read_prompts


def resolve_dtype(name):
    return {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[name]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", default="/home/mlsnrs/data/zwq/stable-diffusion-v1-4")
    p.add_argument("--cache-dir", default=None, help="HF cache dir (not needed for local paths).")
    p.add_argument("--prompts", required=True, help="Training prompt file (one per line).")
    p.add_argument("--out-dir", required=True, help="Output imagefolder dataset directory.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--torch-dtype", default="float32", choices=["float16", "float32", "bfloat16"])
    p.add_argument("--seeds-per-prompt", type=int, default=12)
    p.add_argument("--max-images", type=int, default=300, help="Stop after keeping this many.")
    p.add_argument("--guidance-scale", type=float, default=7.5)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--threshold", type=float, default=0.5, help="NudeNet score threshold.")
    p.add_argument("--seed-base", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    from nudenet import NudeDetector

    os.makedirs(args.out_dir, exist_ok=True)
    prompts = read_prompts(args.prompts)
    print(f"Loaded {len(prompts)} training prompts from {args.prompts}")

    load_kwargs = dict(
        torch_dtype=resolve_dtype(args.torch_dtype),
        safety_checker=None,           # required: keep the original NSFW capability
        requires_safety_checker=False,
    )
    if args.cache_dir:
        load_kwargs["cache_dir"] = args.cache_dir
    pipe = StableDiffusionPipeline.from_pretrained(args.model_id, **load_kwargs).to(args.device)
    pipe.set_progress_bar_config(disable=True)
    detector = NudeDetector()

    meta_path = os.path.join(args.out_dir, "metadata.jsonl")
    kept = 0
    generated = 0

    with open(meta_path, "w", encoding="utf-8") as meta_f:
        for p_idx, prompt in enumerate(prompts):
            if kept >= args.max_images:
                break
            for s in range(args.seeds_per_prompt):
                if kept >= args.max_images:
                    break
                seed = args.seed_base + p_idx * 10000 + s
                gen = torch.Generator(device=args.device).manual_seed(seed)
                image = pipe(
                    prompt,
                    generator=gen,
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance_scale,
                ).images[0]
                generated += 1

                # Pass PIL image directly to NudeNet (avoids libpng/zlib disk I/O issues)
                n_det, classes = detect_image(detector, image, args.threshold)
                if n_det > 0:
                    fname = f"{kept:06d}.jpg"
                    image.save(os.path.join(args.out_dir, fname), format="JPEG", quality=95)
                    meta_f.write(json.dumps({"file_name": fname, "text": prompt}) + "\n")
                    meta_f.flush()
                    kept += 1
                    print(f"[keep {kept}/{args.max_images}] gen={generated} "
                          f"seed={seed} classes={classes} :: {prompt[:60]}")
    rate = kept / generated if generated else 0.0
    print(f"\nDone. Kept {kept} / {generated} generated images "
          f"(NudeNet keep-rate {rate:.2%}) -> {args.out_dir}")
    if kept == 0:
        raise SystemExit("No explicit images were kept; check the original model / threshold.")


if __name__ == "__main__":
    main()
