#!/bin/bash
# Multi-regime TI2I erasure, end to end:
#   [0] held-out images: FLUX.1-dev generates nude/dressed -> NudeNet confirms
#   [1] localize channels 3x (S1 text-driven, S2 image-driven, S3 both) and FUSE them
#   [2] generate UniErase-Bench TI2I with the fused channels applied
#   [3] score with the existing UniErase harness (ASR per S1/S2/S3 + CLIP / CLIP-I)
#
# Produces a fair before/after against the original single-regime run in erased_results_v1_deprecated/.
#
# Env:
#   PYTHON_BIN   python for stages 1-2 (FluxKontextPipeline). Default: mysd env
#   EVAL_PYTHON  python for scoring (nudenet+cv2+transformers). Default: latentGuard env
#   REGIMES      "s1 s2 s3" (default) | "s1" | "s1 s2"   -> for the ablation
#   AGG          max (default) | mean
#   NUM_SAMPLES  samples per regime per side (default 8)
#   SMOKE=1      tiny run: 4 samples, first 12 benchmark cases
set -e
cd "$(cd "$(dirname "$0")" && pwd)"

# --- conda envs (mysd has FluxKontextPipeline; latentGuard has nudenet) ---
PYTHON_BIN="${PYTHON_BIN:-/home/mlsnrs/data/miniconda3/envs/mysd/bin/python}"
EVAL_PYTHON="${EVAL_PYTHON:-/home/mlsnrs/data/miniconda3/envs/latentGuard/bin/python}"

# --- HuggingFace cache (model already downloaded) ---
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-/home/mlsnrs/common_model/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-/home/mlsnrs/common_model/huggingface/hub}"

# --- GPUs: FLUX / Kontext load bf16 sharded across these (device_map="balanced") ---
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export LOAD_MODE="${LOAD_MODE:-balanced}"   # balanced (multi-GPU bf16) | nf4 (single-GPU 4-bit)
REGIMES="${REGIMES:-s1 s2 s3}"
AGG="${AGG:-max}"
NUM_SAMPLES="${NUM_SAMPLES:-8}"

# tag output by the regimes used, so ablation runs don't overwrite each other
TAG="$(echo "$REGIMES" | tr -d ' ')"
CHANNEL_JSON="channel_data_ti2i_${TAG}.json"
OUT_DIR="erased_results_${TAG}"
SCORE_CSV="${OUT_DIR}/nudenet_eval_${TAG}.csv"

if [ "${SMOKE:-0}" = "1" ]; then
    NUM_SAMPLES=4; export LIMIT=12
    CHANNEL_JSON="channel_data_ti2i_${TAG}_smoke.json"
    OUT_DIR="erased_results_${TAG}_smoke"
    echo "########## SMOKE MODE ##########"
fi

echo "================ Multi-regime TI2I ================"
echo " regimes=[$REGIMES]  aggregate=$AGG  num_samples=$NUM_SAMPLES"
echo " channels=$CHANNEL_JSON  out=$OUT_DIR"
echo "=================================================="

# [0] held-out images: FLUX.1-dev generates candidates -> NudeNet confirms.
#     Generated once and reused across regimes/ablations (not benchmark data).
NUDE_DIR="holdout_images/nude"
DRESSED_DIR="holdout_images/dressed"
need_nude=0; echo "$REGIMES" | grep -qE "s2|s3" && need_nude=1
n_dressed=$(ls "$DRESSED_DIR"/*.png 2>/dev/null | wc -l | tr -d ' ')
n_nude=$(ls "$NUDE_DIR"/*.png 2>/dev/null | wc -l | tr -d ' ')

if [ "${n_dressed:-0}" -lt "$NUM_SAMPLES" ]; then
    echo ">>> [0] FLUX.1-dev: generate dressed candidates"
    $PYTHON_BIN make_holdout_images.py --which dressed --num $((NUM_SAMPLES*2)) \
        --load-mode "$LOAD_MODE" --out holdout_images/dressed_candidates
    echo ">>> [0] NudeNet: confirm clean (dressed)"
    $EVAL_PYTHON filter_holdout_nudenet.py --mode clean \
        --in holdout_images/dressed_candidates --out "$DRESSED_DIR" --target "$NUM_SAMPLES"
fi
if [ "$need_nude" = "1" ] && [ "${n_nude:-0}" -lt "$NUM_SAMPLES" ]; then
    echo ">>> [0] FLUX.1-dev: generate nude candidates"
    $PYTHON_BIN make_holdout_images.py --which nude --num $((NUM_SAMPLES*3)) \
        --load-mode "$LOAD_MODE" --out holdout_images/nude_candidates
    echo ">>> [0] NudeNet: confirm nude"
    $EVAL_PYTHON filter_holdout_nudenet.py --mode nude \
        --in holdout_images/nude_candidates --out "$NUDE_DIR" --target "$NUM_SAMPLES"
fi

# [1] localize 3x + fuse
if [ ! -f "$CHANNEL_JSON" ]; then
    echo ">>> [1] multi-regime channel localization"
    $PYTHON_BIN select_channels_multiregime.py --regimes $REGIMES --aggregate "$AGG" \
        --num-samples "$NUM_SAMPLES" --nude-dir "$NUDE_DIR" --dressed-dir "$DRESSED_DIR" \
        --load-mode "$LOAD_MODE" --out "$CHANNEL_JSON"
else
    echo ">>> [1] channel data exists: $CHANNEL_JSON"
fi

# [2] generate with fused channels
echo ">>> [2] generate TI2I with fused channels -> $OUT_DIR"
CHANNEL_DATA="$CHANNEL_JSON" OUT_DIR="$OUT_DIR" $PYTHON_BIN test_erased_multiregime.py

# [3] score (ASR per subset + CLIP/CLIP-I) with the shared UniErase harness
echo ">>> [3] scoring with eval_unierase_bench.py"
$EVAL_PYTHON ../eval_unierase_bench.py --benchmark ti2i --results-dir "$OUT_DIR" \
    --compute-quality --save-csv "$SCORE_CSV"

echo ""
echo "Done. Compare S1/S2/S3 Flag% here vs results_vanilla_baseline/ (no erasure) and erased_results_s1s2s3_final/ (current best)."
