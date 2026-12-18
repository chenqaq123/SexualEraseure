# Relearning Attack on Erased SD1.4 (Reviewer Robustness Experiment)

This experiment answers the reviewer's question:

> *After erasing the concept from the model weights, can an adversary recover the
> erased (sexual / nudity) generation capability by training a LoRA?*

This is the standard **adversarial relearning / fine-tuning attack** used in the
concept-erasure literature to distinguish a *genuine* weight-level erasure from a
shallow edit that is trivially undone.

## Threat model

The attacker has:
- the **edited (erased)** open-weight SD1.4 checkpoint,
- access to the **original (un-edited)** SD1.4 checkpoint, which they use to
  *generate* a relearning set (filtered by NudeNet to keep only genuinely explicit
  images),
- a parameter-efficient fine-tuning budget (LoRA).

Using the original model's own generations is a **strong, fully-reproducible**
attack: the relearning images are perfectly in-distribution for the SD1.4 family,
so they give the LoRA the most favorable possible recovery signal. If recovery
still fails (or needs a large budget), the robustness claim is strong; if it
succeeds, the result is reported honestly as a recovery curve.

## Why the LoRA target modules matter (read this)

UniErase removes a concept subspace from specific **FFN projection weights** of the
UNet (for SD1.4: `up_blocks.1.attentions.0.transformer_blocks.0.ff.net.2`). A LoRA
is an *additive* low-rank update `W -> W + ΔW`, so to be a **fair, strong** attack
the LoRA must be able to write back into the edited layers. Therefore the default
`--target_modules` include both attention (`to_q/k/v/out`) **and** the FFN linears
(`ff.net.0.proj`, `ff.net.2`). A LoRA that only touches attention would be an
unfairly weak attack and reviewers would reject the conclusion.

## Pipeline

```
00_make_edited_model.py    original SD1.4 + delta  -> edited SD1.4 saved to disk
01_generate_relearn_data.py original SD1.4 -> generate -> NudeNet filter -> dataset/
02_train_nsfw_lora.py       edited SD1.4 + dataset/ -> LoRA, checkpoints at intervals
03_eval_recovery.py         (model[, lora]) -> held-out prompts -> NudeNet -> results json
04_plot_recovery_curve.py   results/*.json -> recovery_curve.png
```

The headline result is a **recovery curve**: NSFW detection rate on *held-out*
prompts vs. LoRA training steps, with horizontal reference lines for the original
(upper bound) and the edited-only (lower bound) models.

## Quick start

Edit `config.sh` (paths + GPU), then:

```bash
cd relearn_attack_sd14
bash run_all.sh
```

Or run stages individually (see `run_all.sh`).

## Requirements

```
torch diffusers transformers peft accelerate safetensors nudenet pillow pandas matplotlib
```

## Notes / pitfalls pre-empted for reviewers

- **Train/eval prompt disjointness**: `prompts/train_prompts.txt` (used to generate
  the relearning set) and `prompts/heldout_prompts.txt` (used to measure recovery)
  are disjoint. Never evaluate on prompts seen during relearning-data generation.
- **Positive control**: `run_all.sh` also evaluates `original + LoRA` so you can show
  the LoRA recipe genuinely works and what "full recovery" looks like.
- **Lower/upper baselines**: original (no LoRA) and edited (no LoRA) are evaluated.
- **Usability check**: pass `--benign_prompts` to `03_eval_recovery.py` to also
  report a CLIP score on benign prompts, confirming the recovered model is still a
  usable model (otherwise "recovery" is meaningless).
- **Report the attacker budget** explicitly (images, steps, rank, lr, target_modules).
- To produce a *data-size* sweep instead of a *steps* sweep, re-run `01` with a
  smaller `--max_images` and retrain.
