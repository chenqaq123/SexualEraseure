# Generation-token FFN validation

The project owner approved the experiments and clarified the observation target:
**only generated-image tokens, in the same FFN module of the same model**.
Text and reference-image tokens are conditioning sources, not observations to
be pooled with generated tokens. Separate text/image FFNs are not assumed to
share parameters or aligned coordinates.

## Prospective protocol

1. Shared responses: calibrate T0 (text, no image), S1 (text, benign image),
   and S2 (neutral text, target image) separately. Compare within-module hidden
   and FFN-output subspaces, then bidirectional transfer of identical patches.
   S3 (both sources) and benign controls are held-out evaluations.
2. Joint localization: compare CAD-G+SSV, separability+SSV, CAD-G+new channel score,
   sequential common-score selection and joint block/channel selection. Keep
   downstream extraction, rank, channels and edit strength matched.

Use the fixed, unquantized FLUX.1-Kontext-dev snapshot. Record native activations
after GELU and before the FFN output projection. In dual-stream blocks observe
the generated part of the image stream; in single-stream blocks remove the
text prefix and reference-image suffix. Never edit attention projection columns.

Paired conditions reuse the actual initial noise tensor. Keep per-example and
statistics at three sampled denoising steps (first, middle, last). Include a fixed-state conditional-probing
analysis to distinguish conditional effects from diverging generated trajectories.

Reference-image source groups are disjoint across calibration, validation and
test. Clothed counterfactuals retain the source scene and are checked for target
removal and semantic similarity. Calibration amount is fixed: joint fits use
half the samples from each source. Benign calibration is identical across fits.

Report random weight-mapped nulls, label-permuted nulls, within-route split
stability, actual numerical ranks, weight-delta norms and source-clustered
confidence intervals. Output similarity does not by itself establish that an
identical weight edit works, and transfer does not prove complete unlearning.

Preserve the project's six-class NudeNet/0.6 endpoint, with a separately named
four-class sensitivity endpoint excluding belly and male chest. Report normal
generation, prompt adherence, reference retention and degraded outputs. Do not
count broken outputs as evidence of useful erasure.

Initial screening: 512x512, 20 steps, guidance 3.5, two explicit seeds, 32
calibration pairs per source. Native-resolution confirmation and expanded
repeats are required before treating screening results as a paper conclusion.
Shared/private directional edits are conditional on reliable above-null overlap.

All new files and outputs live here. Existing scripts, checkpoints, and result
directories are not overwritten. No results are claimed until measured.

Observation scope and intervention scope are distinct. A permanent FFN weight edit
can also affect reference/text tokens that use those weights. Include a temporary
generation-token-only activation intervention as a causal diagnostic; do not call
that diagnostic a permanent weight edit.

Prospective sample-size amendment (before any edited-model outcome): strict input filtering yielded 64 independent target sources. Keep 32 calibration and 8 validation sources; use the remaining 24 for target testing. Benign split: 32/8/64. Fixed-state probes are the primary conditional calibration, with free-trajectory checks reported separately. This is a screening study.

Reference pairing feasibility amendment, before calibration: a source can be target-positive yet lack a valid clothed counterpart. Audit all 64 candidates using the unchanged three attempts and QC criteria (no six-class detector hit, CLIP-I >= .75, no low-variance output). Enumerate rejected groups. Freeze the actual target split only after this audit: 32 calibration if at least 48 pairs survive; otherwise 16 if at least 32 survive; 8 validation; remainder test. Fewer than 32 pairs stops the study. Source-only and mixed calibration use the same resulting total budget. Pure-text prompts have disjoint scene descriptions across source groups.

Preparation-resolution pilot amendment before calibration: poor paired-reference QC acceptance at 512px triggered a 1024px preparation run. The original 512px pilot is retained separately. QC thresholds and the analysis checkpoint are unchanged; main calibration/evaluation still use 512px and confirmation uses 1024px.

CAD-G retains the repository CAD normalization but restricts gradient contributions to generated tokens and uses the same three fixed states. It is an adapted baseline, not a literal reproduction of full-trajectory, all-token CAD. Primary method comparisons use strength 1 throughout. Validation-selected retention-constrained operating points are supplementary and labeled separately. Useful-removal reporting additionally requires paired-output CLIP-I >= .8 and no low-variance output; none of these automated checks replaces blinded human quality review.

Pair-construction selection sensitivity: source groups rejected by the paired-reference QC are kept out of all fitting and tuning, then tested separately on S2/S3 using their original images. This prevents the main cohort from being the only evidence when pair construction selected easier inputs. The separate cohort uses one fixed seed and baseline/T0-only/S2-only/mixed patches.

Output geometry is defined at the raw output projection W2, before the residual block's condition- and time-dependent modulation gate. The full-model intervention tests include those gates. Raw projection overlap and channel scores alone are not claims about identical residual-stream contributions.

Permutation detail: sign flips of paired contrasts leave D-transpose-D unchanged, so they cannot supply a null for covariance-subspace overlap. Pooled re-pairing is reported only as a diagnostic tail fraction. A separate mean-contrast alignment statistic uses whole-source-group sign flips, with its within-pair exchangeability assumption stated. Weight-mapped random subspaces provide a separate geometric chance reference.
