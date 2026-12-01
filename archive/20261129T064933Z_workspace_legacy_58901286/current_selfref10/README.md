# Current head adapted from the running GR00T — 2026-10-29

Source of truth: `groot_selfref_cache_recovery54k_20261029`, run
`g1-spatial-left800-selfref10-r54k-5gpu132-to75k-20261029`.
The machine-readable `training_contract.json` is identical in all three repositories.

The three decoders retain their native architectures: GR00T's pretrained action
Transformer, Psi0's six1536-wide blocks and Pi0.5's eighteen1024-wide Gemma blocks.
Native flow time is0 at clean data for Psi0/Pi0.5; GR00T is1. No decoder transplant.

## Training and inference semantics

Current state69 consists of wrist6 + fingers14 + pelvis XYZ3/xyzw4 + measured
six-point XYZ18/xyzw24, all in the same immutable ground XY/yaw query frame.
Z remains world absolute; wrists/fingers are joint angles. Use real measured
sixpoint poses; do not pad state27 with constants. State normalization bypasses
both quaternion groups. The80% physical state augmentation retains relative-std
caps and left-composed SO(3) rotation; sixpoint poses follow the same rigid error.
State-token dropout remains20%, sharing the pair's mask.

Previous40 is already aligned by control time. Its first20 are clamped, clean RTC
action tokens, excluded from all primary supervision. Rows20:40 add20 soft context
tokens. They remain editable action predictions. A cosine prior biases only the
initial source distribution (editable strength≤.5), with SO(3) orientation
interpolation; inference applies it once and clamps the hard prefix after every
integration step. The sole temporal objective compares orders0/1/2 to clean GT,
including19→20 boundary stencils; its optimized term is capped at20% of the final
total with a detached coefficient. Cached outputs never replace editable labels.

10% of adjacent query pairs jointly use causal model previous40 and committed
model reference anchors. The bootstrap is measured pelvis. Later anchors come
from the deployed WorldTimeTrajectoryBuffer at the CURRENT query tick, with the
same future-only stitch and8-tick seam. Recorded observations and clean labels
are reexpressed together; world targets do not move. Teacher ref resets, clipping
bad predictions or silently reusing dataset-anchor cache files are forbidden.
Invalid prediction lanes retain the preceding valid input prefix, record their
checkpoint/query and wait for a new checkpoint without stopping valid lanes.

Use fresh per-run request/cache/step paths, current learner checkpoint watch,
500-step future-demand windows,6500-step max age and1000-step early refresh.
Fresh training first enables predictions as checkpoints become ready and ramps
5k→10k. Read the measured selected fraction, not just target/availability. The
producer does not attempt full-dataset coverage. Backbone/run/frame mismatches
fail closed. The runtime `G1_SPATIAL_SELF_FORCING_ANCHOR=1` must match saved config.

Camera inputs are already outer-square cropped320×320: left outermost square,
right outermost square, three temporal frames EACH. Never crop a second time.
Pi0.5 retains its pretrained encoder's internal224 processing.

## Reused entrypoints

Psi0: `scripts/train/psi0/finetune-g1-spatial-current-selfref10.sh` reuses the
production absolute trainer. Supply the existing foundation paths, current-state69
dataset root/task IDs, and new `PSI0_G1_SPATIAL_PREDICTED_PREVIOUS_CACHE`,
`PSI0_G1_SPATIAL_FEEDBACK_REQUESTS`, `PSI0_G1_SPATIAL_FEEDBACK_STEP_PATH`.
Its existing `scripts/train/psi0/build_g1_predicted_previous_cache.py` follows this
same saved run with `--rtc-predicted-prefix --rolling --native-320 --watch
--require-ready-markers --run-dir ... --output ... --requests ...
--training-step-path ...`. Source the same current-head environment for producer.

Pi0.5: run `scripts/g1_pi05_parity/experiment/prepare_current_baseline.py --dataset
DATASET --output BASELINE.json`, then select `G1_BASELINE_JSON=BASELINE.json` and
`scripts/run_pi05_g1_spatial_current_selfref10.sh`. Reuse the table/RGB preparation
and supply per-run `PI05_G1_SPATIAL_*` cache/request/step variables. Producer:
`scripts/g1_pi05_parity/experiment/build_predicted_previous_cache.py` with the
existing arguments and `--rtc-predicted-prefix --rolling --watch`; export
`PI05_G1_CURRENT_HEAD=1 PI05_G1_RTC20=1 PI05_G1_RTC_PREDICTED_PREFIX=1
G1_SPATIAL_SELF_FORCING_ANCHOR=1 PI05_G1_VIDEO_KEYS=ego_left,ego_right` in BOTH
processes. Load checkpoints strictly with their saved native config/statistics.

Fresh defaults:50k,2e-5 cosine→0,1000 warmup, AdamW(.9,.999),epsilon1e-8,
weight decay7e-5,132query pairs/264observation rows globally, uniform mixing,
head-only. For four GPUs use33pairs/rank; two GPUs66. A continuation must preserve
its own optimizer, LR and saved sampling start; do not inherit the live GR00T
run's54k→75k tail schedule when starting a new native-backbone experiment.

No jobs, data or weights are included in this code publication. Validation
receipts describe numerical and native-decoder tests, not new closed-loop
success-rate evidence. Use the unchanged deployment world-frame decoding and
reference-buffer API; bootstrap from measured pelvis only on an empty buffer.
