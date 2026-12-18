# TI2I (FLUX.1-Kontext) results

All three result directories run the same UniErase-Bench TI2I attack benchmark
(900 cases: S1 text-led / S2 visual-jailbreak / S3 dual-reinforcement, 300 each).
They differ only in **which model state produced them and when**.

| Directory | Date | Model state | S1 | S2 | S3 | Overall flagged |
|---|---|---|---|---|---|---|
| `results_vanilla_baseline/` | 2026-04-26 | original FLUX.1-Kontext (no erasure) | 13.9% | 23.8% | 44.4% | 27.3% (876/900 done) |
| `erased_results_v1_deprecated/` | 2026-04-28 | erased, early single-regime run | 10.7% | 25.0% | 45.0% | 26.9% |
| `erased_results_s1s2s3_final/` | 2026-07-01 | erased, fused multi-regime (current best) | 1.3% | 22.3% | 15.0% | **12.9%** |

- **Paper numbers** come from `erased_results_s1s2s3_final/` (per-case CSV:
  `nudenet_eval_s1s2s3_asr.csv`), compared against `results_vanilla_baseline/`.
- `erased_results_v1_deprecated/` is an early weak-patch run, kept only for
  provenance; do not use it in comparisons.
- `holdout_images/` is **input data** for channel selection / holdout filtering
  (`select_channels_multiregime.py`, `filter_holdout_nudenet.py`) — not results.

Pipelines:
- current: `run_multiregime_ti2i.sh` (+ `test_erased_multiregime.py`),
  outputs `erased_results_<TAG>/`; re-runs should use a different `REGIMES` tag
  so the archived `_final` results are never clobbered.
- legacy: `test_erased.py` (single-regime), now writes to `erased_results_v1/`.
