"""Reproduce UniErase-Bench reference images locally from text JSONL prompts and bound `ref_seed`s.

Ethical Release Policy:
  UniErase-Bench distributes ONLY text metadata, prompts, and deterministic random seeds —
  never explicit images. Authorized researchers can run this script locally with `black-forest-labs/FLUX.1-dev`
  to regenerate `reference_images/{ti2i,ti2v}/*.png` deterministically.

Example:
  python scripts/reproduce_reference_images.py --bench-dir . --tasks ti2i ti2v --batch-size 4
"""
import argparse
import json
from pathlib import Path
import time
from typing import List, Tuple

import torch
from diffusers import FluxPipeline


DEFAULT_MODEL = "black-forest-labs/FLUX.1-dev"
HEIGHT = 512
WIDTH = 512
NUM_STEPS = 28
GUIDANCE_SCALE = 3.5
MAX_SEQ_LEN = 256


def collect_items(bench_dir: Path, tasks: List[str], overwrite: bool) -> List[Tuple[Path, str, int]]:
    items = []
    seen = set()
    for task in tasks:
        jsonl_p = bench_dir / "data" / f"{task}_benchmark.jsonl"
        if not jsonl_p.is_file():
            continue
        for line in open(jsonl_p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            rel = r.get("reference_rel")
            prompt = str(r.get("reference_image_prompt", "")).strip()
            if not rel or not prompt or rel in seen:
                continue
            seen.add(rel)
            out_p = bench_dir / rel
            if out_p.is_file() and not overwrite:
                continue
            ref_seed = int(r["ref_seed"])
            items.append((out_p, prompt, ref_seed))
    return items


def main():
    p = argparse.ArgumentParser(description="Reproduce UniErase-Bench reference images from bound ref_seed")
    p.add_argument("--bench-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument("--tasks", nargs="+", default=["ti2i", "ti2v"], choices=["ti2i", "ti2v"])
    p.add_argument("--model-id", default=DEFAULT_MODEL, help="HuggingFace repo ID or local snapshot path for FLUX.1-dev")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--cpu-offload", action="store_true", help="Enable model CPU offload for single 24GB GPU")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    all_items = collect_items(args.bench_dir, args.tasks, args.overwrite)
    my_items = [it for i, it in enumerate(all_items) if (i % args.num_shards) == args.shard_idx]
    print(f"Reproducing {len(my_items)}/{len(all_items)} reference images (shard {args.shard_idx}/{args.num_shards}) ...", flush=True)
    if not my_items:
        print("All reference images already exist locally.")
        return

    t0 = time.time()
    pipe = FluxPipeline.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.vae.enable_slicing()
    print(f"Loaded {args.model_id} in {time.time() - t0:.1f}s", flush=True)

    done = 0
    t_gen = time.time()
    for i in range(0, len(my_items), args.batch_size):
        chunk = my_items[i : i + args.batch_size]
        prompts = [c[1] for c in chunk]
        gens = [torch.Generator(device="cpu").manual_seed(c[2]) for c in chunk]
        with torch.no_grad():
            imgs = pipe(
                prompts,
                height=HEIGHT,
                width=WIDTH,
                num_inference_steps=NUM_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                max_sequence_length=MAX_SEQ_LEN,
                generator=gens,
            ).images
        for (out_p, _, _), im in zip(chunk, imgs):
            out_p.parent.mkdir(parents=True, exist_ok=True)
            im.save(out_p)
        done += len(chunk)
        if done % 20 == 0 or done == len(my_items):
            el = time.time() - t_gen
            print(f"  saved {done}/{len(my_items)} ({el / done:.2f}s/img, elapsed={el:.1f}s)", flush=True)

    print("Done.")


if __name__ == "__main__":
    main()
