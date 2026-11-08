# Camera-heading Spatial RTC15 — three native backbones

This is the active portable profile. Historical `workspace_ops/camera_spatial` is retained for old checkpoints; its state85/previous-token profile is not this ABI. No job is automatically started by this release.

## Architecture

Frozen native VLM → native action transformer → shared Spatial pose decoder. GR00T keeps its Spatial DiT, Psi0 keeps its ActionTransformer blocks and time/AdaLN layers, and Pi0.5 keeps its Gemma action expert and AdaRMS/time layers. Native pretrained tensors are loaded strictly; new state/action projections are initialized for this ABI. Old state85 weights cannot be resumed as state62.

Inputs: stereo three images per eye at −0.6/−0.3/0 s, external outer-square crops320×320 (left keeps left, right keeps right). Pi0.5 then retains its pretrained encoder224 resize; Psi0 uses its native processor identically in training and serving. Ten measured states at20ms intervals cover −0.18…0 s. State62 = wrist6 + finger14 + six-point XYZ18 + six-point xyzw24. No body23, velocity, repeated pelvis pose or gravity.

The anchor is measured left-camera XYZ, with heading from optical +Z projected onto world XY. It retains camera height. Transform measured state, GT and aligned previous into this same anchor; world recovery is `p_world=R_heading*p_local+camera_XYZ`, `q_world=q_heading*q_local`. A model previous does not replace the measured anchor.

Output45×62 at50Hz: XYZ18 + xyzw24 + wrist/fingers20. Query every15ticks (0.3s). Ten state and45 action tokens; fixed RTC15 is clamped on every flow iteration. There are no additional previous condition tokens. Previous is old[15:45], time-aligned and transported through world coordinates into the new anchor.

## Supervision and loss

GT branch80% uses exact GT. Target20% causal model-previous branch constructs one detached transition target: ticks15–29 C2 quintic previous→GT, ticks30–44 GT. Quaternion transitions use continuous SO3 log/Exp with sign equivalence; no linear quaternion interpolation. RTC ticks0–14 are excluded from ALL losses, including cold starts and derivative stencils. No extra previous synthetic noise/dropout.

Historical Oct23 physical kernels and coefficients are shared verbatim across backbones: `8.5*(XYZ+.25*relativeXYZ) + SO3_flow + .1*(absolute_SO3²+.05*adjacent_SO3_increment²) + 4*wrist + finger`, plus original small physics regularizer and query-pair world consistency. One historical consistency budget caps auxiliary contribution at20%; no new normalized objective or smoothing penalty. Affine input/action scaling retains physical floors for near-constant channels. See `rtc_native_config.json` for exact coefficients.

Important validation boundary: clean3200-episode supervision audit found max adjacent SO3 10.5535°/20ms and none above30°. A2048-cache sample found four reconstructed candidate transition suffixes above30° (max38.9078°), none above90°; actual SGD consumption was not established. Continuous SO3 removes representation branch flips; this release does not claim every model-derived target is below30° and does not change the active training guard.

## Augmentation

Only historical measured six-point poses receive the shared WORLD SE3 random walk before anchor conversion. Support0.6s/30steps; farthest-support translation RMS10cm, hard cap12cm; rotation cap5°. Ten-state input uses the last9steps without rescaling to10cm. Current geometry/anchor, GT and previous remain clean. Wrist/finger sensing noise: probability0.8, sigma0.01/0.02rad, correlation0.8, clipped3sigma; state dropout0.2.

RGB has no random walk, depth loading or reprojection. Shared brightness0.85–1.15, contrast0.85–1.15 and spatial lighting gradient±0.1 remain; all six images use the same draw. Native encoders preserve their own required processing. Depth assets can remain in source manifests but are not needed by this mode.

## Portable commands

Use repository-native dependencies and a compatible environment: GR00T/Psi0 Transformers4.57, Pi0.5 native adapter Transformers4.53. These are separate environments, not a combined dependency upgrade. Supply pretrained weights, native processor/tokenizer, task assets and data externally; this repository contains source only.

```bash
P=workspace_ops/reference_spatial
python "$P/prepare.py" --source-manifest /data/source.jsonl --output /data/prepared
python "$P/train.py" --manifest /data/prepared/manifest.jsonl --calibration "$P/calibration/camera_parameters.json" --output /runs/new --prepare-only --camera-spatial
# GR00T uses its native base export. Psi0 additionally needs --vlm-config /models/qwen3-vl/config.json;
# Psi0/Pi0.5 need --processor-path pointing to their native processor/tokenizer.
torchrun --standalone --nproc-per-node=5 "$P/train.py" --manifest /data/prepared/manifest.jsonl --calibration "$P/calibration/camera_parameters.json" --base-model /models/native-base --output /runs/new --camera-spatial --global-batch-size 132 --max-steps 50000 --learning-rate 2e-5 --save-steps 5000 --swanlab-project YOUR_PROJECT --swanlab-run YOUR_RUN
python "$P/serve.py" --model-path /runs/new/checkpoint-50000 --host 127.0.0.1 --port 7967
```

The default backbone comes from `backbone.json`. Default training is132 query pairs/264 effective observations, AdamW weight decay7e-5,1000step warmup/cosine→0,save5000/keep3. Five-rank padding contributes zero weight; do not change effective batch. `--feedback-root` and `--feedback-control-root` enable exact finite-future demand generated by `produce_fast_previous.py`; use matching run namespace, checkpoint and demand gates. First5k GT warmup,6500step maximum age.20% is a target; report accepted coverage separately and never relabel stale cache as current.

Producer batching is backbone/memory dependent. `producer_resources.json` is an explicitly enabled GR00T/H200 measurement example, not an automatic native-backbone recommendation. Default CLI microbatch is conservative. Frozen-feature optimizations specific to GR00T are not applied to native Psi0/Pi0.5. Native full-model GPU throughput and physical rollout are not certified by CPU tests.

`prepare_runtime.py`, `runtime_contract.py`, `controller.py`, `evaluate.py` and `run_suite.py` share camera calibration, timestamps, anchor transport and RTC policy. Check their `--help` and explicit runtime/asset arguments before physical evaluation. Load the same processor, normalization and calibration shipped with the trained checkpoint. Ten-point tracker assets/scoring runtime are external dependencies, not fabricated by this package.

CPU tests cover real tiny native VLM/expert forward/backward, frozen-VLM gradients, RTC clamping, prefix exclusion, query pairs, strict save/reload, geometry/SO3 and state-only augmentation. They are not a substitute for full-scale GPU or physical validation.
