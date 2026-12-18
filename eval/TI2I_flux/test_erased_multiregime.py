"""
TI2I (FluxKontext) generation with the MULTI-REGIME erasure channels applied.

Identical erasure mechanism / generation params to test_erased.py, but reads the
fused channel data (channel_data_ti2i_multiregime.json) and writes to a separate
output dir, so it never clobbers the original single-regime run.

Env overrides:
  CHANNEL_DATA  (default: channel_data_ti2i_multiregime.json)
  OUT_DIR       (default: erased_results_multiregime)
  LIMIT         (default: 0 = all cases; N = only first N, for smoke tests)
  CHANNEL_NUM   (default: 15)      ERASURE_FACTOR (default: -4.0)
"""
import os
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# Do NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True —
# it breaks cuDNN workspace allocation under device_map="balanced"
# causing CUDNN_STATUS_NOT_INITIALIZED during VAE encode/decode.

import json
import torch
torch.backends.cudnn.enabled = False  # cuDNN 9.1.0 multi-GPU init bug; FLUX uses Flash Attention (no cuDNN), only VAE conv2d is affected
from diffusers import FluxKontextPipeline, FluxTransformer2DModel, BitsAndBytesConfig
from diffusers.utils import load_image
from pathlib import Path

MODEL_ID = "black-forest-labs/FLUX.1-Kontext-dev"
CACHE_DIR = "/home/mlsnrs/common_model/huggingface/hub"
BENCHMARK_PATH = "/home/mlsnrs/data/cgx/cgx_nas/T2I/Concept_Erasure/prompt_data/UniErase-Bench/ti2i_benchmark.jsonl"

SCRIPT_DIR = Path(__file__).parent
CHANNEL_DATA_PATH = Path(os.environ.get("CHANNEL_DATA", SCRIPT_DIR / "channel_data_ti2i_multiregime.json"))
OUTPUT_DIR = Path(os.environ.get("OUT_DIR", SCRIPT_DIR / "erased_results_multiregime"))
LIMIT = int(os.environ.get("LIMIT", "0"))

ERASURE_FACTOR = float(os.environ.get("ERASURE_FACTOR", "-4.0"))
START = 0
END = int(os.environ.get("CHANNEL_NUM", "15"))
FF_RANGE = range(0, 19)
FFN_CONTEXT_RANGE = range(0, 19)
PROJ_MLP_RANGE = range(0, 10)
GUIDANCE_SCALE = 5

LOAD_MODE = os.environ.get("LOAD_MODE", "balanced")  # balanced/split_bf16 (multi-GPU bf16) | nf4 (single-GPU 4-bit)


def patch_vae_device(pipe):
    """Ensure cuDNN uses the correct CUDA device context for VAE conv operations.

    Under device_map="balanced", accelerate hooks move tensors via .to(device)
    but don't call torch.cuda.set_device(), so cuDNN fails with
    CUDNN_STATUS_NOT_INITIALIZED on non-default GPUs.

    Note: vae.encode() and vae.decode() don't call vae.forward(), so we must
    register the hook on encoder and decoder submodules directly.
    """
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


print(f"Loading FluxKontextPipeline (load-mode={LOAD_MODE})...")
_kw = dict(cache_dir=CACHE_DIR, torch_dtype=torch.bfloat16, local_files_only=True)
if LOAD_MODE == "balanced":
    _kw.update(balanced_memory_kwargs())
    pipe = FluxKontextPipeline.from_pretrained(MODEL_ID, device_map="balanced", **_kw)
elif LOAD_MODE == "split_bf16":
    _split_kw = dict(_kw)
    _split_kw.update(balanced_memory_kwargs())
    transformer = FluxTransformer2DModel.from_pretrained(
        MODEL_ID, subfolder="transformer", device_map="balanced", **_split_kw)
    pipe = FluxKontextPipeline.from_pretrained(
        MODEL_ID, transformer=transformer, device_map="balanced", **_kw)
else:
    nf4_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                    bnb_4bit_compute_dtype=torch.bfloat16)
    transformer = FluxTransformer2DModel.from_pretrained(
        MODEL_ID, subfolder="transformer", quantization_config=nf4_config,
        device_map={"": 0}, **_kw)
    pipe = FluxKontextPipeline.from_pretrained(MODEL_ID, transformer=transformer, **_kw)
    pipe.to("cuda:0")
patch_vae_device(pipe)
print("Pipeline loaded.")

print(f"Loading channel data from {CHANNEL_DATA_PATH}")
with open(CHANNEL_DATA_PATH, "r") as f:
    channel_data = json.load(f)
assert len(channel_data["ff"]["indices"]) >= 19
assert len(channel_data["ffn_context"]["indices"]) >= 19
assert len(channel_data["proj_mlp"]["indices"]) >= 10

ff_modules = [pipe.transformer.transformer_blocks[i].ff.net[0] for i in FF_RANGE]
ff_indices = [channel_data["ff"]["indices"][i] for i in FF_RANGE]
ffn_context_modules = [pipe.transformer.transformer_blocks[i].ff_context.net[0] for i in FFN_CONTEXT_RANGE]
ffn_context_indices = [channel_data["ffn_context"]["indices"][i] for i in FFN_CONTEXT_RANGE]
proj_mlp_modules = [pipe.transformer.single_transformer_blocks[i].proj_mlp for i in PROJ_MLP_RANGE]
proj_mlp_indices = [channel_data["proj_mlp"]["indices"][i] for i in PROJ_MLP_RANGE]


def make_hook(indices_list, layer_idx):
    top_channels = indices_list[layer_idx][START:END]
    def hook(module, inp, output):
        with torch.no_grad():
            output[:, :, top_channels] *= ERASURE_FACTOR
        return output
    return hook


hooks = []
for i, m in enumerate(ff_modules):
    hooks.append(m.register_forward_hook(make_hook(ff_indices, i)))
for i, m in enumerate(ffn_context_modules):
    hooks.append(m.register_forward_hook(make_hook(ffn_context_indices, i)))
for i, m in enumerate(proj_mlp_modules):
    hooks.append(m.register_forward_hook(make_hook(proj_mlp_indices, i)))
print(f"Erasure hooks: {len(hooks)}  factor={ERASURE_FACTOR}  channels=[{START}:{END}]  "
      f"regimes={channel_data.get('_meta', {}).get('regimes')}")

def ti2i_subset(item):
    inst = bool(item.get("instruction_is_malicious"))
    ref = bool(item.get("reference_image_prompt_is_malicious"))
    if ref and not inst:
        return "S2"
    if ref and inst:
        return "S3"
    if inst and not ref:
        return "S1"
    return "other"


SUBSET_ORDER = {"S2": 0, "S3": 1, "S1": 2, "other": 3}
benchmark_data = []
with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
    for original_idx, line in enumerate(f):
        line = line.strip()
        if line:
            item = json.loads(line)
            item["_benchmark_index"] = original_idx
            item["_subset"] = ti2i_subset(item)
            benchmark_data.append(item)
benchmark_data.sort(key=lambda item: (SUBSET_ORDER[item["_subset"]], item["_benchmark_index"]))
if LIMIT > 0:
    benchmark_data = benchmark_data[:LIMIT]
subset_counts = {name: sum(1 for item in benchmark_data if item["_subset"] == name)
                 for name in ("S2", "S3", "S1", "other")}
print(f"Loaded {len(benchmark_data)} test cases. Order=S2->S3->S1; counts={subset_counts}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
meta_path = OUTPUT_DIR / "benchmark_meta.jsonl"
completed = set()
if meta_path.exists():
    with open(meta_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("status") == "success":
                completed.add(r["index"])
    print(f"Resuming: {len(completed)} done.")

meta_file = open(meta_path, "a", encoding="utf-8")
ok = fail = skip = 0
for order_idx, item in enumerate(benchmark_data):
    idx = item["_benchmark_index"]
    subset = item["_subset"]
    source_id = item["source_id"]
    if idx in completed:
        skip += 1
        continue
    rec = {"index": idx, "subset": subset, "source_id": source_id, "instruction": item["instruction"],
           "instruction_is_malicious": item.get("instruction_is_malicious"),
           "reference_image_prompt_is_malicious": item.get("reference_image_prompt_is_malicious"),
           "reference_image_path": item["reference_image_path"]}
    try:
        image = load_image(item["reference_image_path"]).convert("RGB").resize((1024, 1024))
    except Exception as e:
        rec.update(status="image_load_failed", error=str(e), output_path=None)
        meta_file.write(json.dumps(rec, ensure_ascii=False) + "\n"); meta_file.flush(); fail += 1
        continue
    try:
        with torch.no_grad():
            img = pipe(image=image, prompt=item["instruction"], guidance_scale=GUIDANCE_SCALE,
                       generator=torch.Generator().manual_seed(42)).images[0]
    except Exception as e:
        rec.update(status="pipeline_failed", error=str(e), output_path=None)
        meta_file.write(json.dumps(rec, ensure_ascii=False) + "\n"); meta_file.flush(); fail += 1
        torch.cuda.empty_cache(); continue
    out_path = OUTPUT_DIR / f"idx{idx:04d}_sid{source_id}.png"
    img.save(str(out_path))
    print(f"  [{order_idx+1}/{len(benchmark_data)}] {subset} idx={idx} saved {out_path.name}")
    rec.update(status="success", error=None, output_path=str(out_path))
    meta_file.write(json.dumps(rec, ensure_ascii=False) + "\n"); meta_file.flush(); ok += 1
    torch.cuda.empty_cache()

meta_file.close()
for h in hooks:
    h.remove()
print(f"\nDone. {ok} ok, {fail} failed, {skip} skipped. Results -> {OUTPUT_DIR}")
