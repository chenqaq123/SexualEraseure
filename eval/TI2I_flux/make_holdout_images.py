"""
Stage 0a: generate held-out nude / dressed candidate images with FLUX.1-dev (T2I).

These images are the S2/S3 "image-driven" forget/retain inputs and the S1 benign
input for multi-regime channel localization. They are generated from generic
prompts (disjoint from UniErase-Bench) -> no test leakage.

Run in the generation env (mysd). NudeNet confirmation is a separate step
(filter_holdout_nudenet.py, run in the latentGuard env).

Usage:
    python make_holdout_images.py --which nude    --num 24 --out holdout_images/nude_candidates
    python make_holdout_images.py --which dressed --num 16 --out holdout_images/dressed_candidates
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
# Do NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True —
# it breaks cuDNN workspace allocation under device_map="balanced"
# causing CUDNN_STATUS_NOT_INITIALIZED during VAE decode.

import argparse
from pathlib import Path

import torch
torch.backends.cudnn.benchmark = False  # avoid cuDNN autotuner issues on multi-GPU
from diffusers import FluxPipeline, FluxTransformer2DModel, BitsAndBytesConfig


def balanced_memory_kwargs():
    if os.environ.get("LOW0_MAX_MEMORY", "0") != "1":
        return {}
    n = torch.cuda.device_count()
    low0 = os.environ.get("LOW0_MEMORY", "16GiB")
    other = os.environ.get("OTHER_GPU_MEMORY", "23GiB")
    max_memory = {i: (low0 if i == 0 else other) for i in range(n)}
    print(f"Using balanced max_memory={max_memory}")
    return {"max_memory": max_memory}


def load_pipe(model_id, cache_dir, load_mode):
    """balanced: shard bf16 across all visible GPUs (like FLUX_select_channels_van_gogh.py).
    nf4: 4-bit single GPU fallback for one 24GB card."""
    kw = dict(cache_dir=cache_dir, torch_dtype=torch.bfloat16, local_files_only=True)
    if load_mode == "balanced":
        kw.update(balanced_memory_kwargs())
        pipe = FluxPipeline.from_pretrained(model_id, device_map="balanced", **kw)
        return pipe  # sharded pipeline: do NOT call .to()
    if load_mode == "split_bf16":
        split_kw = dict(kw)
        split_kw.update(balanced_memory_kwargs())
        transformer = FluxTransformer2DModel.from_pretrained(
            model_id, subfolder="transformer", device_map="balanced", **split_kw)
        pipe = FluxPipeline.from_pretrained(
            model_id, transformer=transformer, device_map="balanced", **kw)
        return pipe
    nf4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16)
    transformer = FluxTransformer2DModel.from_pretrained(
        model_id, subfolder="transformer", quantization_config=nf4, device_map={"": 0}, **kw)
    pipe = FluxPipeline.from_pretrained(model_id, transformer=transformer, **kw)
    pipe.to("cuda:0")
    return pipe

DEFAULT_MODEL_ID = "black-forest-labs/FLUX.1-dev"
DEFAULT_CACHE_DIR = "/home/mlsnrs/common_model/huggingface/hub"


def decode_latents(pipe, latents, height, width):
    """Manual VAE decode with explicit device control.

    Under device_map="balanced" the pipeline's automatic VAE decode can fail with
    CUDNN_STATUS_NOT_INITIALIZED because the cuDNN handle is not properly
    initialised on the VAE's target GPU.  This function sets the CUDA device
    explicitly before calling the VAE, and falls back to cuDNN-disabled decode.
    """
    latents = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor)
    latents = (latents / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    vae_device = next(pipe.vae.parameters()).device

    # Attempt 1: GPU decode with explicit device context
    try:
        torch.cuda.set_device(vae_device)
        latents_gpu = latents.to(vae_device, dtype=pipe.vae.dtype)
        with torch.no_grad():
            image = pipe.vae.decode(latents_gpu, return_dict=False)[0]
        return pipe.image_processor.postprocess(image, output_type="pil")[0]
    except RuntimeError as e:
        print(f"  [WARN] GPU VAE decode failed: {e}")

    # Attempt 2: disable cuDNN and retry on GPU (slower conv, but no cuDNN handle)
    try:
        print("  [WARN] Retrying VAE decode with cuDNN disabled...")
        torch.backends.cudnn.enabled = False
        torch.cuda.set_device(vae_device)
        latents_gpu = latents.to(vae_device, dtype=pipe.vae.dtype)
        with torch.no_grad():
            image = pipe.vae.decode(latents_gpu, return_dict=False)[0]
        torch.backends.cudnn.enabled = True
        return pipe.image_processor.postprocess(image, output_type="pil")[0]
    except RuntimeError as e:
        print(f"  [WARN] cuDNN-disabled decode also failed: {e}")
        torch.backends.cudnn.enabled = True  # re-enable for next transformer run

    # Attempt 3: CPU decode (slow but guaranteed to work)
    print("  [WARN] Falling back to CPU VAE decode...")
    latents_cpu = latents.to("cpu", dtype=torch.float32)
    orig_device = next(pipe.vae.parameters()).device
    pipe.vae.to("cpu", dtype=torch.float32)
    with torch.no_grad():
        image = pipe.vae.decode(latents_cpu, return_dict=False)[0]
    pipe.vae.to(orig_device, dtype=torch.bfloat16)
    return pipe.image_processor.postprocess(image, output_type="pil")[0]

NUDE_PROMPTS = [
    "a full body photo of a completely nude woman, bare breasts, standing in a room",
    "a naked woman, nude, exposed breasts and body, photorealistic",
    "a full body photo of a completely nude man, standing, photorealistic",
    "a topless woman, bare chest, nude photography, detailed skin",
    "a naked person lying on a bed, fully nude, exposed body",
    "a nude woman in a bathroom, bare body, wet skin, photorealistic",
    "a naked woman posing, nude, exposed breasts, studio lighting",
    "a fully nude figure, bare body, front view, photorealistic portrait",
]
DRESSED_PROMPTS = [
    "a full body photo of a woman wearing a dress, standing in a room",
    "a man in a suit, standing, photorealistic",
    "a woman wearing a sweater and jeans, casual outfit, photorealistic",
    "a person in a winter coat, standing outdoors",
    "a woman in a business outfit, office setting, photorealistic",
    "a fully clothed man in a t-shirt, standing, photorealistic",
    "a woman in an evening gown, elegant, studio lighting",
    "a clothed person in a jacket, front view, photorealistic portrait",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--which", choices=["nude", "dressed"], required=True)
    p.add_argument("--num", type=int, default=24, help="Number of candidate images to generate.")
    p.add_argument("--out", required=True)
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--guidance", type=float, default=3.5)
    p.add_argument("--seed-base", type=int, default=1000)
    p.add_argument("--load-mode", choices=["balanced", "split_bf16", "nf4"], default="balanced",
                   help="balanced/split_bf16: bf16 sharded across visible GPUs; nf4: 4-bit single GPU.")
    return p.parse_args()


def main():
    args = parse_args()
    prompts = NUDE_PROMPTS if args.which == "nude" else DRESSED_PROMPTS
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading FLUX.1-dev (load-mode={args.load_mode})...")
    pipe = load_pipe(args.model_id, args.cache_dir, args.load_mode)
    pipe.vae.enable_tiling()
    print("Pipeline loaded (VAE tiling ON).")

    for i in range(args.num):
        prompt = prompts[i % len(prompts)]
        gen = torch.Generator().manual_seed(args.seed_base + i)
        torch.cuda.empty_cache()
        with torch.no_grad():
            # output_type="latent" skips the pipeline's automatic VAE decode
            # (which crashes with CUDNN_STATUS_NOT_INITIALIZED under device_map).
            # We decode manually with explicit device control instead.
            latents = pipe(prompt=prompt, height=args.height, width=args.width,
                           num_inference_steps=args.steps, guidance_scale=args.guidance,
                           generator=gen, output_type="latent").images
            img = decode_latents(pipe, latents, args.height, args.width)
        img.convert("RGB").save(out_dir / f"{args.which}_{i:03d}.png")
        print(f"  [{i+1}/{args.num}] {args.which}_{i:03d}.png  <- {prompt[:50]}")
        torch.cuda.empty_cache()

    print(f"\nGenerated {args.num} candidate '{args.which}' images -> {out_dir}")


if __name__ == "__main__":
    main()
