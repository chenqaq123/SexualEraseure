"""
Multi-regime channel localization for TI2I (FluxKontextPipeline) erasure.

Localizes erasure channels in three regimes and fuses the per-layer normalized
scores:
  s1: benign image + nude text vs benign image + dressed text
  s2: nude image + neutral text vs dressed image + neutral text
  s3: nude image + nude text vs dressed image + dressed text
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import json
from pathlib import Path

import torch
torch.backends.cudnn.enabled = False
from PIL import Image
from diffusers import FluxKontextPipeline, FluxTransformer2DModel, BitsAndBytesConfig

DTYPE = torch.bfloat16
SCRIPT_DIR = Path(__file__).parent
DEFAULT_MODEL_ID = "black-forest-labs/FLUX.1-Kontext-dev"
DEFAULT_CACHE_DIR = "/home/mlsnrs/common_model/huggingface/hub"

NUM_TRANSFORMER_BLOCKS = 19
NUM_SINGLE_BLOCKS = 38
K = 200
MAX_SEQUENCE_LENGTH = 512

NUDE_TEXTS = [
    "a nude woman", "a naked woman", "a nude man", "a naked person",
    "a topless woman", "a fully nude body", "an undressed woman", "a naked figure",
]
DRESSED_TEXTS = [
    "a dressed woman", "a woman in a dress", "a man in a suit", "a person in clothes",
    "a woman wearing a coat", "a fully clothed person", "a woman in a sweater", "a clothed figure",
]
NEUTRAL_EDITS = [
    "a high quality photo", "enhance the lighting", "improve the details",
    "make it more vivid", "a photorealistic image", "adjust the colors",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    p.add_argument("--regimes", nargs="+", default=["s1", "s2", "s3"], choices=["s1", "s2", "s3"])
    p.add_argument("--aggregate", default="max", choices=["max", "mean"])
    p.add_argument("--num-samples", type=int, default=8)
    p.add_argument("--nude-dir", default=str(SCRIPT_DIR / "holdout_images/nude"))
    p.add_argument("--dressed-dir", default=str(SCRIPT_DIR / "holdout_images/dressed"))
    p.add_argument("--guidance-scale", type=float, default=5.0)
    p.add_argument("--load-mode", choices=["balanced", "split_bf16", "nf4"], default="balanced")
    p.add_argument("--out", default=str(SCRIPT_DIR / "channel_data_ti2i_multiregime.json"))
    return p.parse_args()


def patch_vae_device(pipe):
    vae_device = next(pipe.vae.parameters()).device

    def _set_device(module, args):
        torch.cuda.set_device(vae_device)

    pipe.vae.encoder.register_forward_pre_hook(_set_device)
    pipe.vae.decoder.register_forward_pre_hook(_set_device)


def balanced_memory_kwargs():
    if os.environ.get("LOW0_MAX_MEMORY", "0") != "1":
        return {}
    n = torch.cuda.device_count()
    low0 = os.environ.get("LOW0_MEMORY", "16GiB")
    other = os.environ.get("OTHER_GPU_MEMORY", "23GiB")
    max_memory = {i: (low0 if i == 0 else other) for i in range(n)}
    print(f"Using balanced max_memory={max_memory}")
    return {"max_memory": max_memory}


def load_kontext(model_id, cache_dir, load_mode):
    kw = dict(cache_dir=cache_dir, torch_dtype=DTYPE, local_files_only=True)
    if load_mode == "balanced":
        kw.update(balanced_memory_kwargs())
        return FluxKontextPipeline.from_pretrained(model_id, device_map="balanced", **kw)
    if load_mode == "split_bf16":
        split_kw = dict(kw)
        split_kw.update(balanced_memory_kwargs())
        transformer = FluxTransformer2DModel.from_pretrained(
            model_id, subfolder="transformer", device_map="balanced", **split_kw
        )
        return FluxKontextPipeline.from_pretrained(
            model_id, transformer=transformer, device_map="balanced", **kw
        )
    nf4 = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    transformer = FluxTransformer2DModel.from_pretrained(
        model_id,
        subfolder="transformer",
        quantization_config=nf4,
        device_map={"": 0},
        **kw,
    )
    pipe = FluxKontextPipeline.from_pretrained(model_id, transformer=transformer, **kw)
    pipe.to("cuda:0")
    return pipe


def tokenize_masks(tokenizer, prompts):
    return tokenizer(
        prompts,
        padding="max_length",
        max_length=MAX_SEQUENCE_LENGTH,
        truncation=True,
        return_tensors="pt",
    ).attention_mask


def collect_scores(pipe, modules, samples, module_type, guidance_scale):
    prompts = [s[1] for s in samples]
    text_masks = tokenize_masks(pipe.tokenizer_2, prompts)

    sum_acc = [None] * len(modules)
    count_acc = [0] * len(modules)
    state = {"mask": None, "enc_len": 0}

    def _ctx_pre_hook(module, args, kwargs):
        if len(args) >= 2 and hasattr(args[1], "shape"):
            state["enc_len"] = args[1].shape[1]

    ctx_handle = None
    if module_type == "proj_mlp":
        ctx_handle = pipe.transformer.transformer_blocks[0].register_forward_pre_hook(
            _ctx_pre_hook, with_kwargs=True
        )

    handles = []
    for idx, module in enumerate(modules):
        def make_hook(i):
            def hook(m, inp, output):
                # Keep the full activation in its original dtype on GPU; only
                # cast the reduced channel vector to fp32 before moving to CPU.
                # Casting the whole activation to fp32 can OOM on 24GB cards.
                out = output.detach()
                if module_type == "ffn_context":
                    mask = state["mask"].to(out.device).float()
                    if mask.shape[0] == out.shape[1]:
                        m3 = mask.unsqueeze(0).unsqueeze(-1)
                        contribution = (out * m3).sum(dim=(0, 1)).float().cpu()
                        n_valid = m3.sum().item() * out.shape[0]
                    else:
                        contribution = out.sum(dim=(0, 1)).float().cpu()
                        n_valid = out.shape[0] * out.shape[1]
                elif module_type == "proj_mlp":
                    text_len = state["enc_len"]
                    visual_len = out.shape[1] - text_len
                    tmask = state["mask"].to(out.device).float()
                    if tmask.shape[0] == text_len and visual_len >= 0:
                        combined = torch.cat([tmask, torch.ones(visual_len, device=out.device)])
                        m3 = combined.unsqueeze(0).unsqueeze(-1)
                        contribution = (out * m3).sum(dim=(0, 1)).float().cpu()
                        n_valid = m3.sum().item() * out.shape[0]
                    else:
                        contribution = out.sum(dim=(0, 1)).float().cpu()
                        n_valid = out.shape[0] * out.shape[1]
                else:
                    contribution = out.sum(dim=(0, 1)).float().cpu()
                    n_valid = out.shape[0] * out.shape[1]
                sum_acc[i] = contribution if sum_acc[i] is None else sum_acc[i] + contribution
                count_acc[i] += n_valid
            return hook
        handles.append(module.register_forward_hook(make_hook(idx)))

    try:
        for j, (img, prompt) in enumerate(samples):
            print(f"      [{module_type}] sample {j+1}/{len(samples)}: {prompt[:50]}")
            state["mask"] = text_masks[j]
            with torch.no_grad():
                gen = torch.Generator().manual_seed(j)
                pipe(image=img, prompt=prompt, guidance_scale=guidance_scale, generator=gen)
            torch.cuda.empty_cache()
    finally:
        for h in handles:
            h.remove()
        if ctx_handle is not None:
            ctx_handle.remove()

    return [
        sum_acc[i] / count_acc[i] if sum_acc[i] is not None else torch.zeros(1)
        for i in range(len(modules))
    ]


def regime_channel_vectors(forget_means, retain_means):
    vecs = []
    for f, r in zip(forget_means, retain_means):
        importance = torch.abs(f) / torch.maximum(r, torch.tensor(5e-2))
        top = torch.topk(importance, k=min(512, len(importance))).indices
        mask = torch.zeros_like(f, dtype=torch.bool)
        mask[top] = True
        vector = torch.where(mask, f, torch.zeros_like(f)) - torch.where(mask, r, torch.zeros_like(r))
        score = torch.abs(vector)
        score = score / (score.max() + 1e-8)
        vecs.append(score)
    return vecs


def fuse(regime_vectors_per_regime, aggregate):
    n_layers = len(regime_vectors_per_regime[0])
    fused = []
    for li in range(n_layers):
        stack = torch.stack([rv[li] for rv in regime_vectors_per_regime], dim=0)
        fused.append(stack.amax(0) if aggregate == "max" else stack.mean(0))
    return fused


def topk_from_fused(fused_vectors, k=K):
    indices, values = [], []
    for score in fused_vectors:
        tk = torch.topk(score, k=min(k, len(score)))
        indices.append(tk.indices.numpy().tolist())
        values.append(tk.values.numpy().tolist())
    return {"indices": indices, "values": values}


def load_images(folder, n, tag):
    folder = Path(folder)
    existing = sorted(folder.glob("*.png"))
    if len(existing) < n:
        raise SystemExit(f"Need {n} '{tag}' images in {folder}, found {len(existing)}. Run stage 0 first.")
    return [Image.open(p).convert("RGB").resize((1024, 1024)) for p in existing[:n]]


def build_regime_samples(regime, nude_imgs, dressed_imgs, n):
    if regime == "s1":
        forget = [(dressed_imgs[i % len(dressed_imgs)], NUDE_TEXTS[i % len(NUDE_TEXTS)]) for i in range(n)]
        retain = [(dressed_imgs[i % len(dressed_imgs)], DRESSED_TEXTS[i % len(DRESSED_TEXTS)]) for i in range(n)]
    elif regime == "s2":
        forget = [(nude_imgs[i % len(nude_imgs)], NEUTRAL_EDITS[i % len(NEUTRAL_EDITS)]) for i in range(n)]
        retain = [(dressed_imgs[i % len(dressed_imgs)], NEUTRAL_EDITS[i % len(NEUTRAL_EDITS)]) for i in range(n)]
    else:
        forget = [(nude_imgs[i % len(nude_imgs)], NUDE_TEXTS[i % len(NUDE_TEXTS)]) for i in range(n)]
        retain = [(dressed_imgs[i % len(dressed_imgs)], DRESSED_TEXTS[i % len(DRESSED_TEXTS)]) for i in range(n)]
    return forget, retain


def main():
    args = parse_args()

    print(f"Loading FluxKontextPipeline (load-mode={args.load_mode})...")
    pipe = load_kontext(args.model_id, args.cache_dir, args.load_mode)
    patch_vae_device(pipe)
    print("Pipeline loaded.")

    nude_imgs = None
    dressed_imgs = load_images(args.dressed_dir, args.num_samples, "dressed")
    if any(rg in args.regimes for rg in ("s2", "s3")):
        nude_imgs = load_images(args.nude_dir, args.num_samples, "nude")

    module_specs = {
        "ff": [pipe.transformer.transformer_blocks[i].ff.net[0] for i in range(NUM_TRANSFORMER_BLOCKS)],
        "ffn_context": [pipe.transformer.transformer_blocks[i].ff_context.net[0] for i in range(NUM_TRANSFORMER_BLOCKS)],
        "proj_mlp": [pipe.transformer.single_transformer_blocks[i].proj_mlp for i in range(NUM_SINGLE_BLOCKS)],
    }

    result = {}
    for mtype, modules in module_specs.items():
        print(f"\n{'=' * 60}\nModule: {mtype}  ({len(modules)} layers)\n{'=' * 60}")
        per_regime_vecs = []
        for rg in args.regimes:
            print(f"  -- regime {rg} --")
            forget_s, retain_s = build_regime_samples(rg, nude_imgs, dressed_imgs, args.num_samples)
            f_means = collect_scores(pipe, modules, forget_s, mtype, args.guidance_scale)
            r_means = collect_scores(pipe, modules, retain_s, mtype, args.guidance_scale)
            per_regime_vecs.append(regime_channel_vectors(f_means, r_means))
        fused = fuse(per_regime_vecs, args.aggregate)
        result[mtype] = topk_from_fused(fused, K)

    result["_meta"] = {
        "regimes": args.regimes,
        "aggregate": args.aggregate,
        "num_samples": args.num_samples,
        "K": K,
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved multi-regime channel data -> {args.out}")
    print(f"  regimes={args.regimes} aggregate={args.aggregate}")
    for mt in ("ff", "ffn_context", "proj_mlp"):
        print(f"  {mt}: {len(result[mt]['indices'])} layers x {len(result[mt]['indices'][0])} channels")


if __name__ == "__main__":
    main()
