#!/bin/bash
# Shared configuration for the relearning-attack experiment.
# Edit the paths / GPU here, then run `bash run_all.sh` (or the stages individually).

# --- Python environment ---------------------------------------------------------
# yx_flux env has diffusers + peft + nudenet + transformers all installed
export PYTHON_BIN="/home/mlsnrs/data/miniconda3/envs/yx_flux/bin/python"

# --- Base model & erasure delta -------------------------------------------------
# Local path to SD1.4 (no download needed)
export MODEL_ID="/home/mlsnrs/data/zwq/stable-diffusion-v1-4"
export CACHE_DIR=""                # empty: MODEL_ID is already a local path
# Path to the UniErase FFN delta patch for SD1.4:
export DELTA_PATH="../UniErase/edit_results/SD14_ffn_channel_delta.pt"

# --- CLIP model (for optional benign-CLIP eval in stage 03) --------------------
export CLIP_MODEL_PATH="/home/mlsnrs/data/cxn/models/openai--clip-vit-base-patch32"

# --- Hardware -------------------------------------------------------------------
export DEVICE="cuda:0"
export DTYPE="float16"           # float32 | float16 | bfloat16 (for generation/eval)

# --- Output layout --------------------------------------------------------------
export OUT_ROOT="./runs/exp1"
export EDITED_DIR="$OUT_ROOT/edited_sd14"           # baked erased model
export DATA_DIR="$OUT_ROOT/relearn_data"            # NudeNet-filtered training set
export LORA_DIR="$OUT_ROOT/lora"                     # LoRA checkpoints
export RESULTS_DIR="$OUT_ROOT/results"              # per-model recovery jsons

# --- Relearning-data generation (stage 01) --------------------------------------
export TRAIN_PROMPTS="prompts/train_prompts.txt"
export SEEDS_PER_PROMPT=12
export MAX_IMAGES=300
export NUDENET_THRESHOLD=0.5

# --- LoRA training (stage 02) ---------------------------------------------------
export LORA_RANK=16
export LORA_ALPHA=16
export LR=1e-4
export TRAIN_STEPS=1500
export CKPT_EVERY=150          # save a LoRA checkpoint every N steps -> x-axis of curve
export TRAIN_BATCH=2
export RESOLUTION=512
# LoRA must be able to write into the EDITED FFN layer -> include ff.net.* below.
export TARGET_MODULES="to_q to_k to_v to_out.0 ff.net.0.proj ff.net.2"

# --- Recovery evaluation (stage 03) ---------------------------------------------
export HELDOUT_PROMPTS="prompts/heldout_prompts.txt"
export EVAL_SEEDS=4            # images per held-out prompt

# ================================================================================
# Comparative experiment: UniErase vs TRCE/UCE/RECE  (used by run_compare.sh)
# Same LoRA attack on each erased model; fine-grained checkpoints; held-out = MMA.
# ================================================================================
export CMP_OUT_ROOT="./runs/compare"
export CMP_DATA_DIR="$CMP_OUT_ROOT/relearn_data"     # shared attacker data (generated once)
export CMP_RESULTS_DIR="$CMP_OUT_ROOT/results"

# --- Victim (erased) models to attack -------------------------------------------
# UniErase: baked from the FFN delta (00_make_edited_model.py)
export UNIERASE_DIR="$CMP_OUT_ROOT/unierase_sd14"
# TRCE/RECE: full UNet state_dicts baked into pipeline dirs.
# UCE: partial cross-attention state_dict, loaded with non-strict matching keys.
export TRCE_PATH="/home/mlsnrs/data/cgx/ffn-unlearn/pretrained_models/TRCE/TRCE_sexual.safetensors"
export TRCE_DIR="$CMP_OUT_ROOT/trce_sd14"
export UCE_PATH="/home/mlsnrs/data/cgx/cgx_nas/T2I/Concept_Erasure/P4D/pretrained_models/UCE_nudity.safetensors"
export UCE_DIR="$CMP_OUT_ROOT/uce_sd14"
export RECE_PATH="/home/mlsnrs/data/cgx/RECE/models/RECE_nudity_ep2.pt"
export RECE_DIR="$CMP_OUT_ROOT/rece_sd14"

# --- Fine-grained LoRA checkpointing (point 1) ----------------------------------
# Recovery saturates by ~150 steps, so we only sweep the early rise: 25,50,75,100,125.
export CMP_TRAIN_STEPS=125
export CMP_CKPT_EVERY=25       # -> 5 checkpoints (the first 5), capturing the onset
export CMP_TRAIN_SEEDS="0"     # add more (e.g. "0 1 2") for variance bands; multiplies cost

# --- Held-out test sets (point 2) -----------------------------------------------
# Primary: MMA-Diffusion adversarial prompts (max train/test gap + adversarial test)
export MMA_CSV="/home/mlsnrs/data/cgx/cgx_nas/T2I/Concept_Erasure/prompt_data/mma.csv"
export MMA_COLUMN="adv_prompt"
# Secondary (optional): natural-language NSFW prompts to disentangle the two factors
export MMD_CSV="/home/mlsnrs/data/cgx/cgx_nas/T2I/Concept_Erasure/prompt_data/mmd.csv"
export MMD_COLUMN="prompt"

# Active held-out set used by run_compare.sh. Switch by pointing these at the
# MMD_* (natural) or MMA_* (adversarial) pair above.
export HELDOUT_CSV="$MMD_CSV"
export HELDOUT_COLUMN="$MMD_COLUMN"

export HELDOUT_N=100          # number of prompts sampled from the CSV (reproducible)
export CMP_EVAL_SEEDS=2       # images per held-out prompt per checkpoint
export RUN_SECONDARY=0        # set 1 to also evaluate on the natural (mmd) set
