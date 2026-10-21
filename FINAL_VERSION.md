# Final version — verified RTC20 absolute policy

Branch: `final-version`. This is **not residual prediction**. Historical names
(`receding_v2`, `absolute_previous40`) remain for checkpoint/import compatibility.
Do not rename saved config keys or tensor groups.

Source: completed H200 run
`g1-spatial-rightmono600-hands27-headonly-rtc20-resume25k-2gpu66-50k-20261021`,
checkpoint 50000, 2026-10-21. Its fresh ten-scene physical evaluation completed
9/10 successfully (one bottle landed on floor). No runtime-invalid cases.

## Fixed contract

- Frozen GR00T N1.7 backbone; action-head-only optimization.
- Right-eye raw 1280×720, center crop `[280,0,720,720]`, resize320×320;
  three images `[-2,-1,0]`. Preserve the checkpoint's native saved processor.
- Current state27: wrists6, measured finger angles14, actual pelvis position3
  and xyzw4 in the reference ground anchor. No velocities, gravity or state history.
- Anchor: preceding reference XY/yaw, Z=0. Absolute output60×62:
  six keypoints position18, quaternion24, wrist6, finger14. XY anchor-relative;
  Z world-absolute; rotations unit xyzw, restored with anchor yaw.
- Query every20 ticks at50Hz. Previous aligned40 is transport only; standard
  RTC clamps its first20 rows (nominal old[20:40]) as clean known action tokens.
  Training uses demonstration prefixes; inference uses preceding predictions.
  All prefix primary/physical/SO3/overlap losses are masked. No40 extra tokens.
- No external cache producers/injection, no importance sampling, uniform mixing.
- Global132 query pairs=264 observation rows, accumulation1 (2 GPUs×66 pairs).
- 50k steps, peakLR2e-5, warmup1000, cosine to0, weight decay7e-5.
- Physical state noise is training-only; rotation noise uses normalized SO3
  composition, not additive quaternion components. RTC prefix noise is disabled.

## Training

Reuse `examples/G1Spatial/finetune_final_version.sh` after GPU/host admission.
Set `WORK_ROOT`, `TRAIN_DATASET`, `TRAIN_BASE_MODEL`, `RUN_OVERRIDE`,
`CUDA_VISIBLE_DEVICES`. Original preprocessing/model/loss logic is reused, not
reimplemented. To resume full optimizer/scheduler state also set
`TRAIN_RESUME_STEP`; checkpoint must include optimizer, scheduler and rank RNGs.
The wrapper does not automatically choose GPUs, install environments, delete
outputs or launch cache workers. Inspect `h200_profiles` for exact historical
launch provenance; those profiles contain H200-specific paths and are not portable.
SwanLab uses the existing offline-log bridge, not embedded credentials.

Runtime/evaluation code and entrypoints are in companion
`GuanyuCai-SJTU/vla-humanoid`, also branch `final-version`; see `FINAL_VERSION.md`.
Weights are transferred separately, never committed to Git.
