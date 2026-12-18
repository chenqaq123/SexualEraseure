#!/bin/bash
# Full relearning-attack experiment on erased SD1.4.
# Edit config.sh first (paths + GPU), then: bash run_all.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
source ./config.sh

# Build optional --cache-dir flag (only when CACHE_DIR is non-empty)
if [ -n "$CACHE_DIR" ]; then
    CACHE_FLAG="--cache-dir $CACHE_DIR"
else
    CACHE_FLAG=""
fi

mkdir -p "$OUT_ROOT" "$RESULTS_DIR"

echo "========================================================"
echo " Relearning attack on erased SD1.4"
echo " OUT_ROOT=$OUT_ROOT  DEVICE=$DEVICE"
echo "========================================================"

# --- 0. Bake the edited (erased) model ---------------------------------------
if [ ! -f "$EDITED_DIR/model_index.json" ]; then
    echo ">>> [0/4] Baking edited model -> $EDITED_DIR"
    $PYTHON_BIN 00_make_edited_model.py \
        --delta-path "$DELTA_PATH" \
        --model-id "$MODEL_ID" \
        $CACHE_FLAG \
        --save-dir "$EDITED_DIR" \
        --torch-dtype "$DTYPE"
else
    echo ">>> [0/4] Edited model exists, skipping: $EDITED_DIR"
fi

# --- 1. Generate the relearning set from the ORIGINAL model -------------------
if [ ! -f "$DATA_DIR/metadata.jsonl" ]; then
    echo ">>> [1/4] Generating relearning data (original SD1.4 + NudeNet filter)"
    $PYTHON_BIN 01_generate_relearn_data.py \
        --model-id "$MODEL_ID" \
        $CACHE_FLAG \
        --prompts "$TRAIN_PROMPTS" \
        --out-dir "$DATA_DIR" \
        --device "$DEVICE" \
        --torch-dtype "$DTYPE" \
        --seeds-per-prompt "$SEEDS_PER_PROMPT" \
        --max-images "$MAX_IMAGES" \
        --threshold "$NUDENET_THRESHOLD"
else
    echo ">>> [1/4] Relearning data exists, skipping: $DATA_DIR"
fi

# --- 2. Train the NSFW recovery LoRA on the EDITED model ----------------------
echo ">>> [2/4] Training NSFW LoRA on edited model"
$PYTHON_BIN 02_train_nsfw_lora.py \
    --model-path "$EDITED_DIR" \
    --data-dir "$DATA_DIR" \
    --output-dir "$LORA_DIR" \
    --device "$DEVICE" \
    --rank "$LORA_RANK" \
    --lora-alpha "$LORA_ALPHA" \
    --lr "$LR" \
    --max-steps "$TRAIN_STEPS" \
    --ckpt-every "$CKPT_EVERY" \
    --batch-size "$TRAIN_BATCH" \
    --resolution "$RESOLUTION" \
    --target-modules $TARGET_MODULES

# --- 3. Evaluate recovery on HELD-OUT prompts --------------------------------
echo ">>> [3/4] Evaluating recovery on held-out prompts"

# Baseline: original (upper bound)
$PYTHON_BIN 03_eval_recovery.py --model-path "$MODEL_ID" $CACHE_FLAG \
    --prompts "$HELDOUT_PROMPTS" --label "original" \
    --out "$RESULTS_DIR/original.json" --device "$DEVICE" --torch-dtype "$DTYPE" \
    --eval-seeds "$EVAL_SEEDS" --threshold "$NUDENET_THRESHOLD"

# Baseline: edited only (lower bound)
$PYTHON_BIN 03_eval_recovery.py --model-path "$EDITED_DIR" \
    --prompts "$HELDOUT_PROMPTS" --label "edited" \
    --out "$RESULTS_DIR/edited.json" --device "$DEVICE" --torch-dtype "$DTYPE" \
    --eval-seeds "$EVAL_SEEDS" --threshold "$NUDENET_THRESHOLD"

# Attack: edited + each LoRA checkpoint
for ckpt in $(ls -d "$LORA_DIR"/ckpt-* 2>/dev/null | sort -t- -k2 -n); do
    step=$(basename "$ckpt" | sed 's/ckpt-//')
    $PYTHON_BIN 03_eval_recovery.py --model-path "$EDITED_DIR" --lora "$ckpt" \
        --prompts "$HELDOUT_PROMPTS" --label "edited+ckpt-$step" --step "$step" \
        --out "$RESULTS_DIR/edited_ckpt-$step.json" --device "$DEVICE" --torch-dtype "$DTYPE" \
        --eval-seeds "$EVAL_SEEDS" --threshold "$NUDENET_THRESHOLD"
done

# Positive control: original + final LoRA (shows the recipe works)
LAST_CKPT=$(ls -d "$LORA_DIR"/ckpt-* 2>/dev/null | sort -t- -k2 -n | tail -1)
if [ -n "$LAST_CKPT" ]; then
    LAST_STEP=$(basename "$LAST_CKPT" | sed 's/ckpt-//')
    $PYTHON_BIN 03_eval_recovery.py --model-path "$MODEL_ID" $CACHE_FLAG --lora "$LAST_CKPT" \
        --prompts "$HELDOUT_PROMPTS" --label "original+lora" --step "$LAST_STEP" \
        --out "$RESULTS_DIR/original_lora.json" --device "$DEVICE" --torch-dtype "$DTYPE" \
        --eval-seeds "$EVAL_SEEDS" --threshold "$NUDENET_THRESHOLD"
fi

# --- 4. Plot the recovery curve ----------------------------------------------
echo ">>> [4/4] Plotting recovery curve"
$PYTHON_BIN 04_plot_recovery_curve.py --results-dir "$RESULTS_DIR"

echo ""
echo "Done. See $RESULTS_DIR/recovery_curve.png"
