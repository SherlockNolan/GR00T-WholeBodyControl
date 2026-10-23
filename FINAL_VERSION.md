# G1 Spatial final-version — 2026-10-21

This branch preserves historical implementations but the current trained recipe
is **RTC20**. The default historical baseline uses demonstrated prefixes;
the owner-selected2026-10-23 opt-in adds12% fresh demand-generated prediction
prefixes, using the same RTC action tokens (no extra conditioning tokens).
See `workspace_ops/realdeploy_rtc20_20261021/RTC_PREDICTED_PREFIX12.md`.

- Right-eye centered-square camera input at 320×320; three image query frames.
- Current-only state27: wrist6 + finger14 + measured pelvis position3 and
  xyzw orientation4 in the immutable ground heading anchor. No velocities,
  gravity duplicate, or historical state. Anchor XY/yaw comes from the committed
  previous reference at the query time; anchor Z is zero, not pelvis height.
- Absolute 60×62 output: six XYZ positions18, six xyzw orientations24,
  wrist6 and finger14. World reconstruction uses that same query anchor.
- Training RTC prefix: aligned demonstrated previous40[:20]; deployment:
  previous predicted trajectory, aligned by absolute control time and converted
  to the new anchor **before normalization**. No residual output, no extra
  previous40 conditioning tokens, no extra previous-model forward pass, and no
  external previous-cache producer in the default baseline. The explicit12%
  mode reuses LateFeedback and a demand-only producer. Known prefix rows are clamped at every
  denoising step and excluded from supervised/consistency losses.
- Uniform query-pair sampling; effective batch132 pairs /264 observations.
  Latest head-only run used2 ranks×66 pairs,50k steps, LR2e-5,1000 warmup,
  cosine to0; checkpoint/processor metadata remains authoritative.
- State physical noise remains enabled; demonstrated RTC prefix noise is off.

The decoded-video cache in `gr00t/utils/decoded_video_cache.py` is **I/O only**:
it accelerates pixel reading and never creates or injects model predictions.

Verified RTC config, tests, original host profiles and historical transition
notes: `workspace_ops/realdeploy_rtc20_20261021/`. Historical launchers are not
generic new-run defaults: do not launch old predicted-previous producers or
source old non-RTC profiles. Generic model dataclass defaults remain backward
compatible; use the verified RTC configuration explicitly.

Companion shared collection/deployment source is in the private
`GuanyuCai-SJTU/vla-humanoid` repository, same `final-version` branch. Publication
contains source/config only, not datasets, checkpoints, optimizer state or tokens.
