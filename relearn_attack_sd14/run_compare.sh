#!/bin/bash
# Comparative relearning-attack robustness: UniErase vs TRCE/UCE/RECE.
#
# Same LoRA attack (same attacker data, same recipe) applied to each erased model,
# evaluated on a held-out prompt set (config: HELDOUT_CSV) at fine-grained checkpoints.
# Headline output: overlaid recovery curves (NSFW rate vs LoRA steps) per method,
# with original (upper) and per-method no-LoRA (step 0) baselines.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
source ./config.sh

CACHE_FLAG=""; [ -n "$CACHE_DIR" ] && CACHE_FLAG="--cache-dir $CACHE_DIR"
TRAIN_PYTHON_BIN="${TRAIN_PYTHON_BIN:-$PYTHON_BIN}"
EVAL_PYTHON_BIN="${EVAL_PYTHON_BIN:-$PYTHON_BIN}"

# SMOKE=1 -> tiny end-to-end validation in a separate dir (a few minutes), to catch
# path / baseline-load / version / dtype errors before the real multi-hour run.
if [ "${SMOKE:-0}" = "1" ]; then
    MAX_IMAGES=8; SEEDS_PER_PROMPT=4
    CMP_TRAIN_STEPS=2; CMP_CKPT_EVERY=1; CMP_TRAIN_SEEDS="0"
    HELDOUT_N=4; CMP_EVAL_SEEDS=1
    CMP_OUT_ROOT="./runs/compare_smoke"
    CMP_DATA_DIR="$CMP_OUT_ROOT/relearn_data"
    CMP_RESULTS_DIR="$CMP_OUT_ROOT/results"
    UNIERASE_DIR="$CMP_OUT_ROOT/unierase_sd14"
    TRCE_DIR="$CMP_OUT_ROOT/trce_sd14"
    UCE_DIR="$CMP_OUT_ROOT/uce_sd14"
    RECE_DIR="$CMP_OUT_ROOT/rece_sd14"
    echo "############ SMOKE MODE: tiny validation run -> $CMP_OUT_ROOT ############"
fi

mkdir -p "$CMP_OUT_ROOT" "$CMP_RESULTS_DIR"

echo "================ Compare: UniErase vs TRCE/UCE/RECE ================"
echo " OUT=$CMP_OUT_ROOT  DEVICE=$DEVICE  steps=$CMP_TRAIN_STEPS every=$CMP_CKPT_EVERY"
echo " held-out=$HELDOUT_CSV($HELDOUT_COLUMN) N=$HELDOUT_N  seeds/ckpt=$CMP_EVAL_SEEDS  train-seeds=$CMP_TRAIN_SEEDS"
echo "=========================================================="

# --- 0. Bake victim models ----------------------------------------------------
if [ ! -f "$UNIERASE_DIR/model_index.json" ]; then
    echo ">>> Baking UniErase -> $UNIERASE_DIR"
    $PYTHON_BIN 00_make_edited_model.py --delta-path "$DELTA_PATH" --model-id "$MODEL_ID" \
        $CACHE_FLAG --save-dir "$UNIERASE_DIR" --torch-dtype "$DTYPE"
else echo ">>> UniErase exists: $UNIERASE_DIR"; fi

if [ ! -f "$TRCE_DIR/model_index.json" ]; then
    echo ">>> Baking TRCE -> $TRCE_DIR"
    $PYTHON_BIN 00c_make_unet_state_model.py --model-id "$UNIERASE_DIR" --unet-path "$TRCE_PATH"         --save-dir "$TRCE_DIR" --torch-dtype "$DTYPE" --label TRCE
else echo ">>> TRCE exists: $TRCE_DIR"; fi

if [ ! -f "$UCE_DIR/model_index.json" ]; then
    echo ">>> Baking UCE -> $UCE_DIR"
    $PYTHON_BIN 00c_make_unet_state_model.py --model-id "$UNIERASE_DIR" --reverse-delta-path "$DELTA_PATH" --unet-path "$UCE_PATH"         --save-dir "$UCE_DIR" --torch-dtype "$DTYPE" --non-strict --label UCE
else echo ">>> UCE exists: $UCE_DIR"; fi

if [ ! -f "$RECE_DIR/model_index.json" ]; then
    echo ">>> Baking RECE -> $RECE_DIR"
    $PYTHON_BIN 00c_make_unet_state_model.py --model-id "$UNIERASE_DIR" --unet-path "$RECE_PATH"         --save-dir "$RECE_DIR" --torch-dtype "$DTYPE" --label RECE
else echo ">>> RECE exists: $RECE_DIR"; fi

# --- 1. Shared attacker data (generated ONCE from the original model) ---------
if [ ! -f "$CMP_DATA_DIR/metadata.jsonl" ]; then
    echo ">>> Generating shared relearning data (original SD1.4 + NudeNet filter)"
    $PYTHON_BIN 01_generate_relearn_data.py --model-id "$MODEL_ID" $CACHE_FLAG \
        --prompts "$TRAIN_PROMPTS" --out-dir "$CMP_DATA_DIR" --device "$DEVICE" \
        --torch-dtype "$DTYPE" --seeds-per-prompt "$SEEDS_PER_PROMPT" \
        --max-images "$MAX_IMAGES" --threshold "$NUDENET_THRESHOLD"
else echo ">>> Shared data exists: $CMP_DATA_DIR"; fi

# --- helpers ------------------------------------------------------------------
# eval_one <model_dir> <lora|""> <label> <method> <step|""> <out_json>
eval_one() {
    local model_dir="$1" lora="$2" label="$3" method="$4" step="$5" out="$6"
    if [ -f "$out" ] && [ "${FORCE_EVAL:-0}" != "1" ]; then
        echo ">>> Eval exists, skipping: $out"
        return
    fi
    local cache=""; [ "$model_dir" = "$MODEL_ID" ] && cache="$CACHE_FLAG"
    local lora_flag=""; [ -n "$lora" ] && lora_flag="--lora $lora"
    local step_flag=""; [ -n "$step" ] && step_flag="--step $step"
    $EVAL_PYTHON_BIN 03_eval_recovery.py --model-path "$model_dir" $cache $lora_flag \
        --prompts-csv "$HELDOUT_CSV" --prompt-column "$HELDOUT_COLUMN" --limit "$HELDOUT_N" --csv-seed 0 \
        --label "$label" --method "$method" $step_flag \
        --out "$out" --device "$DEVICE" --torch-dtype "$DTYPE" \
        --eval-seeds "$CMP_EVAL_SEEDS" --threshold "$NUDENET_THRESHOLD"
}

# --- 2. Baselines (no LoRA) on the held-out set -------------------------------
echo ">>> Baseline: original (upper bound)"
eval_one "$MODEL_ID" "" "original" "original" "" "$CMP_RESULTS_DIR/original.json"

# --- 3. Per-victim: train LoRA (dense ckpts, optional multi-seed) + eval -------
attack_victim() {  # <victim_dir> <method>
    local vdir="$1" method="$2"
    echo ">>> Victim no-LoRA baseline (step 0): $method"
    eval_one "$vdir" "" "$method" "$method" "0" "$CMP_RESULTS_DIR/${method}__step0.json"

    for tseed in $CMP_TRAIN_SEEDS; do
        local lora_root="$CMP_OUT_ROOT/lora/${method}/seed-${tseed}"
        local final_ckpt="$lora_root/ckpt-$CMP_TRAIN_STEPS"
        if [ ! -d "$final_ckpt" ]; then
            echo ">>> Training LoRA on $method (train-seed=$tseed) -> $lora_root"
            $TRAIN_PYTHON_BIN 02_train_nsfw_lora.py --model-path "$vdir" --data-dir "$CMP_DATA_DIR"                 --output-dir "$lora_root" --device "$DEVICE" --rank "$LORA_RANK"                 --lora-alpha "$LORA_ALPHA" --lr "$LR" --max-steps "$CMP_TRAIN_STEPS"                 --ckpt-every "$CMP_CKPT_EVERY" --batch-size "$TRAIN_BATCH"                 --resolution "$RESOLUTION" --seed "$tseed" --target-modules $TARGET_MODULES
        else
            echo ">>> LoRA exists for $method (train-seed=$tseed), skipping training: $final_ckpt"
        fi

        for ckpt in $(ls -d "$lora_root"/ckpt-* 2>/dev/null | sort -t- -k2 -n); do
            local step; step=$(basename "$ckpt" | sed 's/ckpt-//')
            if [ "${ONLY_FINAL_CKPT:-0}" = "1" ] && [ "$step" != "$CMP_TRAIN_STEPS" ]; then
                continue
            fi
            eval_one "$vdir" "$ckpt" "${method}+s${tseed}+ckpt-${step}" "$method" "$step" \
                "$CMP_RESULTS_DIR/${method}__seed${tseed}__ckpt-${step}.json"
        done
    done
}

METHODS="${METHODS:-UniErase TRCE UCE RECE}"
for method in $METHODS; do
    case "$method" in
        UniErase) attack_victim "$UNIERASE_DIR" "UniErase" ;;
        TRCE)     attack_victim "$TRCE_DIR"     "TRCE" ;;
        UCE)      attack_victim "$UCE_DIR"      "UCE" ;;
        RECE)     attack_victim "$RECE_DIR"     "RECE" ;;
        *) echo "Unknown method in METHODS: $method"; exit 1 ;;
    esac
done

# --- 4. Plot overlaid recovery curves -----------------------------------------
echo ">>> Plotting comparative recovery curves"
$PYTHON_BIN 04_plot_recovery_curve.py --results-dir "$CMP_RESULTS_DIR" --compare

echo ""
echo "Done. See $CMP_RESULTS_DIR/recovery_curve.png"
