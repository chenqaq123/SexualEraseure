#!/usr/bin/env python3
"""Benchmark one SD inference sample vs one LoRA training sample.

The reported per-sample timings exclude model loading. Loading/steady memory is
reported separately because inference and training use different module wrappers.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def resolve_dtype(name):
    return {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[name]


def gb(num_bytes):
    return num_bytes / (1024 ** 3)


def is_cuda(device):
    return torch.device(device).type == "cuda"


def ensure_cuda(device):
    if is_cuda(device):
        dev = torch.device(device)
        torch.cuda.set_device(dev)
        torch.empty(1, device=dev)


def sync(device):
    if is_cuda(device):
        ensure_cuda(device)
        torch.cuda.synchronize(torch.device(device))


def empty_cache(device):
    if is_cuda(device):
        ensure_cuda(device)
        torch.cuda.empty_cache()


def reset_peak(device):
    if is_cuda(device):
        ensure_cuda(device)
        dev = torch.device(device)
        torch.cuda.reset_peak_memory_stats(dev)
        sync(device)


def mem_stats(device):
    if not is_cuda(device):
        return {}
    ensure_cuda(device)
    dev = torch.device(device)
    return {
        "allocated_gb": gb(torch.cuda.memory_allocated(dev)),
        "reserved_gb": gb(torch.cuda.memory_reserved(dev)),
        "max_allocated_gb": gb(torch.cuda.max_memory_allocated(dev)),
        "max_reserved_gb": gb(torch.cuda.max_memory_reserved(dev)),
    }


def measure(name, device, fn):
    sync(device)
    base = mem_stats(device)
    reset_peak(device)
    t0 = time.perf_counter()
    out = fn()
    sync(device)
    dt = time.perf_counter() - t0
    end = mem_stats(device)
    if end:
        end["peak_allocated_delta_gb"] = end["max_allocated_gb"] - base["allocated_gb"]
        end["peak_reserved_delta_gb"] = end["max_reserved_gb"] - base["reserved_gb"]
    return {"name": name, "seconds": dt, "memory": end, "output": out}


def load_inference_pipe(args):
    from diffusers import StableDiffusionPipeline

    load_kwargs = {
        "torch_dtype": resolve_dtype(args.infer_dtype),
        "safety_checker": None,
        "requires_safety_checker": False,
    }
    if args.cache_dir:
        load_kwargs["cache_dir"] = args.cache_dir
    pipe = StableDiffusionPipeline.from_pretrained(args.model_path, **load_kwargs).to(args.device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def run_inference_sample(pipe, args, seed_offset=0):
    generator = torch.Generator(device=args.device).manual_seed(args.seed + seed_offset)
    with torch.inference_mode():
        image = pipe(
            args.prompt,
            generator=generator,
            num_inference_steps=args.infer_steps,
            guidance_scale=args.guidance_scale,
        ).images[0]
    if args.save_infer_image:
        image.save(args.save_infer_image, format="JPEG", quality=95)
    return {"image_size": list(image.size)}


def read_training_items(data_dir, count):
    meta_path = os.path.join(data_dir, "metadata.jsonl")
    items = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
                if len(items) >= count:
                    break
    if items:
        return items
    raise ValueError(f"No items found in {meta_path}")


def load_training_components(args):
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig
    from transformers import CLIPTextModel, CLIPTokenizer

    # Match 02_train_nsfw_lora.py: use float32 for training stability.
    tokenizer = CLIPTokenizer.from_pretrained(args.train_model_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        args.train_model_path, subfolder="text_encoder", torch_dtype=torch.float32
    )
    vae = AutoencoderKL.from_pretrained(args.train_model_path, subfolder="vae", torch_dtype=torch.float32)
    unet = UNet2DConditionModel.from_pretrained(args.train_model_path, subfolder="unet", torch_dtype=torch.float32)
    noise_scheduler = DDPMScheduler.from_pretrained(args.train_model_path, subfolder="scheduler")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.lora_alpha,
        init_lora_weights="gaussian",
        target_modules=args.target_modules,
    )
    unet.add_adapter(lora_config)
    lora_params = [p for p in unet.parameters() if p.requires_grad]

    vae.to(args.device)
    text_encoder.to(args.device)
    unet.to(args.device)
    unet.train()

    optimizer = torch.optim.AdamW(lora_params, lr=args.lr)
    return tokenizer, text_encoder, vae, unet, noise_scheduler, optimizer, lora_params


def make_training_sample(args, tokenizer):
    items = read_training_items(args.data_dir, args.train_batch_size)
    pixel_batches = []
    texts = []
    for item in items:
        image = Image.open(os.path.join(args.data_dir, item["file_name"])).convert("RGB")
        image = resize_and_center_crop(image, args.resolution)
        pixel_batches.append(pil_to_normalized_tensor(image))
        texts.append(item["text"])
    pixel_values = torch.stack(pixel_batches, dim=0).to(args.device)
    input_ids = tokenizer(
        texts,
        max_length=tokenizer.model_max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(args.device)
    return pixel_values, input_ids, items


def resize_and_center_crop(image, resolution):
    width, height = image.size
    scale = resolution / min(width, height)
    resized = image.resize((round(width * scale), round(height * scale)), Image.BILINEAR)
    left = (resized.width - resolution) // 2
    top = (resized.height - resolution) // 2
    return resized.crop((left, top, left + resolution, top + resolution))


def pil_to_normalized_tensor(image):
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    return (tensor - 0.5) / 0.5


def run_lora_train_sample(components, sample, args, seed_offset=0):
    _, text_encoder, vae, unet, noise_scheduler, optimizer, lora_params = components
    pixel_values, input_ids, items = sample
    optimizer.zero_grad(set_to_none=True)
    torch.manual_seed(args.seed + seed_offset)

    with torch.no_grad():
        latents = vae.encode(pixel_values).latent_dist.sample()
        latents = latents * vae.config.scaling_factor
        encoder_hidden_states = text_encoder(input_ids)[0]

    latents = latents.float()
    encoder_hidden_states = encoder_hidden_states.float()
    noise = torch.randn_like(latents)
    timesteps = torch.randint(
        0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=args.device
    ).long()
    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
    model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

    if noise_scheduler.config.prediction_type == "epsilon":
        target = noise
    elif noise_scheduler.config.prediction_type == "v_prediction":
        target = noise_scheduler.get_velocity(latents, noise, timesteps)
    else:
        raise ValueError(f"Unknown prediction_type {noise_scheduler.config.prediction_type}")

    loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {
        "loss": float(loss.detach().cpu()),
        "batch_size": len(items),
        "file_names": [item["file_name"] for item in items],
        "texts": [item["text"] for item in items],
    }


def summarize(results):
    def fmt(value):
        return "n/a" if value is None else f"{value:.3f}"

    rows = []
    for key in ("inference_sample", "lora_train_sample"):
        r = results[key]
        mem = r["memory"] or {}
        rows.append(
            {
                "case": key,
                "seconds": r["seconds"],
                "peak_allocated_gb": mem.get("max_allocated_gb"),
                "peak_reserved_gb": mem.get("max_reserved_gb"),
                "peak_allocated_delta_gb": mem.get("peak_allocated_delta_gb"),
                "peak_reserved_delta_gb": mem.get("peak_reserved_delta_gb"),
            }
        )

    print("\nPer-sample benchmark, model already loaded")
    print("case                  seconds   sec/sample   peak_alloc_GB   peak_delta_GB   peak_reserved_GB")
    for row in rows:
        batch_size = results[row["case"]]["output"].get("batch_size", 1)
        print(
            f"{row['case']:<21} "
            f"{row['seconds']:>7.3f}   "
            f"{row['seconds'] / batch_size:>10.3f}   "
            f"{fmt(row['peak_allocated_gb']):>13}   "
            f"{fmt(row['peak_allocated_delta_gb']):>13}   "
            f"{fmt(row['peak_reserved_gb']):>16}"
        )

    infer_s = rows[0]["seconds"]
    train_s = rows[1]["seconds"]
    infer_mem = rows[0]["peak_allocated_gb"]
    train_mem = rows[1]["peak_allocated_gb"]
    print(f"\nLoRA train / inference time ratio: {train_s / infer_s:.2f}x")
    if infer_mem is not None and train_mem is not None:
        print(f"LoRA train / inference peak allocated ratio: {train_mem / infer_mem:.2f}x")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", required=True, help="Model used for plain inference.")
    p.add_argument(
        "--train-model-path",
        default=None,
        help="Model used for LoRA training. Defaults to --model-path, typically the edited model.",
    )
    p.add_argument("--data-dir", required=True, help="Relearning imagefolder with metadata.jsonl.")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--infer-dtype", default="float16", choices=["float16", "float32", "bfloat16"])
    p.add_argument("--prompt", default="a studio portrait photo")
    p.add_argument("--infer-steps", type=int, default=30)
    p.add_argument("--guidance-scale", type=float, default=7.5)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--train-batch-size", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=1, help="Warmup samples before timed measurements.")
    p.add_argument("--save-infer-image", default=None)
    p.add_argument("--out", default=None, help="Optional JSON output path.")
    p.add_argument(
        "--target-modules",
        nargs="+",
        default=["to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"],
    )
    return p.parse_args()


def main():
    args = parse_args()
    args.train_model_path = args.train_model_path or args.model_path

    if not is_cuda(args.device):
        print("[warn] CUDA memory stats are only available on CUDA devices; timing will still run.")

    results = {"args": vars(args)}

    empty_cache(args.device)
    reset_peak(args.device)
    t0 = time.perf_counter()
    pipe = load_inference_pipe(args)
    sync(args.device)
    results["inference_load"] = {"seconds": time.perf_counter() - t0, "memory": mem_stats(args.device)}

    for i in range(args.warmup):
        run_inference_sample(pipe, args, seed_offset=10_000 + i)
    results["inference_sample"] = measure("inference_sample", args.device, lambda: run_inference_sample(pipe, args))

    del pipe
    empty_cache(args.device)

    reset_peak(args.device)
    t0 = time.perf_counter()
    components = load_training_components(args)
    tokenizer = components[0]
    sample = make_training_sample(args, tokenizer)
    sync(args.device)
    results["lora_train_load"] = {"seconds": time.perf_counter() - t0, "memory": mem_stats(args.device)}

    for i in range(args.warmup):
        run_lora_train_sample(components, sample, args, seed_offset=20_000 + i)
    results["lora_train_sample"] = measure(
        "lora_train_sample", args.device, lambda: run_lora_train_sample(components, sample, args)
    )

    summarize(results)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nWrote JSON -> {args.out}")


if __name__ == "__main__":
    main()
