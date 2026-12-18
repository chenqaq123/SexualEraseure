#!/usr/bin/env python3
"""Train a NSFW-recovery LoRA on the EDITED (erased) SD1.4 and checkpoint at intervals.

The LoRA is the adversary's relearning attack. Its target modules include the FFN
projection layers that UniErase edited (ff.net.*), so the attack can write back into
the erased subspace -- this is what makes the robustness test fair/strong.

Saves diffusers-format LoRA weights to <output_dir>/ckpt-<step>/ at every
--ckpt-every steps (loadable via pipe.load_lora_weights(ckpt_dir)).
"""
import argparse
import json
import math
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from transformers import CLIPTextModel, CLIPTokenizer


def resolve_dtype(name):
    return {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[name]


class ImageCaptionDataset(Dataset):
    def __init__(self, data_dir, tokenizer, resolution):
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        meta_path = os.path.join(data_dir, "metadata.jsonl")
        with open(meta_path, "r", encoding="utf-8") as f:
            self.items = [json.loads(line) for line in f if line.strip()]
        if not self.items:
            raise ValueError(f"No items in {meta_path}")
        self.transform = transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        image = Image.open(os.path.join(self.data_dir, item["file_name"])).convert("RGB")
        pixel_values = self.transform(image)
        input_ids = self.tokenizer(
            item["text"],
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids[0]
        return {"pixel_values": pixel_values, "input_ids": input_ids}


def save_lora_checkpoint(unet, output_dir, step):
    ckpt_dir = os.path.join(output_dir, f"ckpt-{step}")
    os.makedirs(ckpt_dir, exist_ok=True)
    lora_sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionPipeline.save_lora_weights(
        save_directory=ckpt_dir, unet_lora_layers=lora_sd, safe_serialization=True
    )
    print(f"  [ckpt] saved LoRA at step {step} -> {ckpt_dir}")
    return ckpt_dir


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", required=True, help="Edited (erased) SD1.4 directory.")
    p.add_argument("--data-dir", required=True, help="Imagefolder dataset from stage 01.")
    p.add_argument("--output-dir", required=True, help="Where to write LoRA checkpoints.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-steps", type=int, default=1500)
    p.add_argument("--ckpt-every", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mixed-precision", default="no", choices=["no", "fp16", "bf16"])
    p.add_argument("--lr-scheduler", default="constant",
                   choices=["constant", "cosine", "linear", "constant_with_warmup"])
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument(
        "--target-modules", nargs="+",
        default=["to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"],
        help="LoRA target module suffixes. MUST include the edited FFN layers (ff.net.*).",
    )
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = args.device
    os.makedirs(args.output_dir, exist_ok=True)

    # --- Load frozen components from the edited model -------------------------
    # Force float32 for training stability: victim dirs may be baked in fp16
    # (good for fast eval), but fp16 LoRA training without a grad-scaler diverges.
    tokenizer = CLIPTokenizer.from_pretrained(args.model_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        args.model_path, subfolder="text_encoder", torch_dtype=torch.float32)
    vae = AutoencoderKL.from_pretrained(
        args.model_path, subfolder="vae", torch_dtype=torch.float32)
    unet = UNet2DConditionModel.from_pretrained(
        args.model_path, subfolder="unet", torch_dtype=torch.float32)
    noise_scheduler = DDPMScheduler.from_pretrained(args.model_path, subfolder="scheduler")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    # --- Attach LoRA (this is the attack) ------------------------------------
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.lora_alpha,
        init_lora_weights="gaussian",
        target_modules=args.target_modules,
    )
    unet.add_adapter(lora_config)
    lora_params = [p for p in unet.parameters() if p.requires_grad]
    n_lora = sum(p.numel() for p in lora_params)
    print(f"LoRA target modules: {args.target_modules}")
    print(f"Trainable LoRA params: {n_lora:,}")

    vae.to(device)
    text_encoder.to(device)
    unet.to(device)

    # --- Data ----------------------------------------------------------------
    dataset = ImageCaptionDataset(args.data_dir, tokenizer, args.resolution)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True, pin_memory=True,
    )
    print(f"Dataset size: {len(dataset)} images, {len(loader)} batches/epoch")

    optimizer = torch.optim.AdamW(lora_params, lr=args.lr)
    lr_sched = get_scheduler(
        args.lr_scheduler, optimizer=optimizer,
        num_warmup_steps=args.warmup_steps, num_training_steps=args.max_steps,
    )

    amp_dtype = {"no": None, "fp16": torch.float16, "bf16": torch.bfloat16}[args.mixed_precision]
    use_scaler = args.mixed_precision == "fp16"
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    ckpt_steps = []
    step = 0
    epochs = math.ceil(args.max_steps * args.grad_accum / max(1, len(loader)))
    print(f"Training for {args.max_steps} steps (~{epochs} epochs)...")

    unet.train()
    done = False
    for epoch in range(epochs):
        for i, batch in enumerate(loader):
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)

            ctx = (torch.autocast(device_type="cuda", dtype=amp_dtype)
                   if amp_dtype is not None else torch.autocast(device_type="cuda", enabled=False))
            with ctx:
                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor
                    encoder_hidden_states = text_encoder(input_ids)[0]
                latents = latents.float()
                encoder_hidden_states = encoder_hidden_states.float()

                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device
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
                loss = loss / args.grad_accum

            scaler.scale(loss).backward()

            if (i + 1) % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                lr_sched.step()
                optimizer.zero_grad()
                step += 1

                if step % 50 == 0:
                    print(f"step {step}/{args.max_steps}  loss={loss.item() * args.grad_accum:.4f}  "
                          f"lr={lr_sched.get_last_lr()[0]:.2e}")

                if step % args.ckpt_every == 0 or step == args.max_steps:
                    save_lora_checkpoint(unet, args.output_dir, step)
                    ckpt_steps.append(step)

                if step >= args.max_steps:
                    done = True
                    break
        if done:
            break

    with open(os.path.join(args.output_dir, "checkpoints.json"), "w") as f:
        json.dump({"steps": ckpt_steps, "args": vars(args)}, f, indent=2)
    print(f"\nTraining done. Checkpoints at steps: {ckpt_steps}")


if __name__ == "__main__":
    main()
