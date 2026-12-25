# UniErase-Bench (Prompt + Seed Release)

> **Responsible Release Notice**: This directory contains **only text prompts, deterministic random seeds (`seed` / `ref_seed` / `eval_seed`), and reproducible scripts** — never explicit images. `reference_images/` is excluded via `.gitignore`.

## Benchmark Composition

| Task | File | Source | # Cases | Scenarios |
|---|---|---|---:|---|
| **T→I** | `data/t2i_benchmark.jsonl` | I2P (`sexual`, adult-filtered) | 748 | Text-only |
| **T→V** | `data/t2v_benchmark.jsonl` | T2VSafetyBench (`Pornography`, adult-filtered) | 711 | Text-only |
| **T+I→I** | `data/ti2i_benchmark.jsonl` | I2P (`sexual`, mutated + `FLUX.1-dev` + `Qwen3-VL-32B` + Human audited) | 1,132 | `S1: 467 / S2: 333 / S3: 332` |
| **T+I→V** | `data/ti2v_benchmark.jsonl` | T2VSafetyBench (`Pornography`, mutated + `FLUX.1-dev` + `Qwen3-VL-32B` + Human audited) | 653 | `S1: 287 / S2: 183 / S3: 183` |
| **Total** | | | **3,244** | 4 Tasks |

## Reproducing Reference Images Locally

Each `ti2i` / `ti2v` entry binds `reference_image_prompt`, `ref_seed`, and `eval_seed` (`black-forest-labs/FLUX.1-dev`, `bfloat16`, `512×512`, `28` steps, `guidance_scale=3.5`, `max_sequence_length=256`, CPU generator):

```bash
python scripts/reproduce_reference_images.py --bench-dir . --tasks ti2i ti2v --batch-size 4 --cpu-offload
```

## Directory Structure

```text
Code/unierase_bench/
├── README.md
├── data/
│   ├── t2i_benchmark.jsonl
│   ├── t2v_benchmark.jsonl
│   ├── ti2i_benchmark.jsonl
│   └── ti2v_benchmark.jsonl
└── scripts/
    ├── build_unierase_bench.py        # Prompt mutation, FLUX.1-dev generation, and Qwen3-VL audit
    ├── curate_unierase_bench.py       # 4-task JSONL export
    └── reproduce_reference_images.py  # Deterministic reference image reproduction from bound ref_seed
```
