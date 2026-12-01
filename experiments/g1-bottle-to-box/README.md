# One GR00T Spatial DiT with three vision-language backbones

The shared SpatialVLA implementation is in `src/g1_reference_spatial`. GR00T, Psi0 and Pi0.5 use the exact same `g1_reference_spatial.rtc_shared.reference.ReferenceSpatialActionHead` class, AlternateVLDiT, action encoder, state conditioner, Spatial decoder, RTC flow integration and objective. Only the frozen VLM, its native image/token processing and an optional external feature-width bridge differ. Psi0 ActionTransformer and Pi0.5 action-expert weights are not used. The native Gemma implementation remains only inside Pi0.5's frozen VLM.

Default head:32 DiT blocks,32heads×48dimensions (1536token width),1024output width, common2048 VLM feature width and4VLM self-attention blocks. Ten state tokens plus45 action tokens; no extra previous tokens. Previous and generated actions share the action encoder. Head-only optimization retains the historical frozen unused state_encoder. All3 initialize from the same GR00T action-head checkpoint and an isolated CPU seed42 for new adapters. Missing/incompatible DiT trunk weights are rejected.

Input state10×62 every20ms; RGB3 genuine historical exposures at−0.6/−0.3/0s, each320×320, mono or stereo. Dataset sampling may use every recorded10Hz exposure. No repeated frames are fabricated as genuine history. External image/camera geometry and state/action packing are common; Pi0.5 keeps its native224 encoder resize internally. Anchor:measured camera XY and optical-forward heading,world Z origin0. Output45×62 at20ms, query period0.3s,4flow integration steps. Aligned previous30 is old[15:45], reexpressed through world coordinates into the current measured anchor; predictions never redefine that anchor.

The only supervision trajectory is a detached reference. Actual valid RTC ticks0–14 are fixed boundary context. GT rows use the GT suffix. Causal model-previous rows follow previous at15 and smoothly transition by quintic/SO3 interpolation to GT at29;30–44 remain GT. Previous receives no artificial noise or dropout. Current measured-history walk, wrist/finger sensing noise, state dropout and photometric augmentation retain the admitted settings. Flow latent noise remains distinct from previous/state augmentation.

Primary loss is `8.5*(XYZ+.25*same-tick-pair-XYZ)+SO3_flow+.1*SO3_endpoint+4*wrist+finger`, using the same reference and suffix mask. Relative quaternion-increment supervision is disabled to avoid duplicating angular-velocity tracking. All temporal terms compare generated motion with that SAME reference:position velocity/acceleration and SO3 increment velocity/acceleration, plus one optional tiny self-acceleration regularizer on XYZ and wrists (not fingers). Coefficients/scales are explicit in [rtc_native_config.json](../../src/g1_reference_spatial/rtc_native_config.json); defaults retain.002/.001 velocity/acceleration weights, angular scales.35rad/s and3.5rad/s², and self weight5e-8.

Backward stencils score endpoints15–44 but retain actual RTC13/14 as context. Thus velocity14→15, acceleration13/14→15 and14/15→16 are included. Prefix values/labels never receive gradients. Unknown prefix context and holes are skipped rather than bridged. There is no cross-query prediction agreement objective, previous-only competing target, special seam loss or seam-specific weight curve. Pair batching/shared flow t remain only for the existing sampler/cache protocol and132pairs/264observations.

All temporal terms share ONE schedule (2000step warmup,8000step smooth ramp) and ONE detached budget: `temporal/(primary+temporal)<=0.20`. The coefficient is detached so clipping does not cancel the temporal gradient. This is a final-total cap, unlike the previous cross-query cap relative to primary. Raw and actual optimized contributions are logged separately as `loss/temporal/*_raw`, `*_weighted` and `metric/temporal/fraction`.

Use the repository's existing environment; additional common-head dependencies are in `requirements.txt`. Psi0 uses Qwen3-VL-compatible Transformers; Pi0.5 retains its existing native Transformers environment. No model, training data or environment is bundled.

```bash
python -m g1_reference_spatial.train --prepare-only --manifest /data/manifest.jsonl --calibration /data/camera_parameters.json --output /runs/new
# GR00T: --base-model is the shared GR00T pretrained checkpoint.
# Psi0/Pi0.5: --base-model is the native VLM/policy checkpoint; also supply
# --action-head-base /models/same-gr00t-base --processor-path /models/native-processor
# Psi0 additionally supplies --vlm-config /models/qwen3-vl/config.json.
torchrun --standalone --nproc-per-node=5 --module g1_reference_spatial.train --manifest /data/manifest.jsonl --calibration /data/camera_parameters.json --base-model /models/base --output /runs/new --camera-spatial --global-batch-size 132 --max-steps 50000 --learning-rate 2e-5 --save-steps 5000
python -m g1_reference_spatial.serve --model-path /runs/new/checkpoint-50000 --host 127.0.0.1 --port 7967
```

The default VLM comes from [backbone.json](../../src/g1_reference_spatial/backbone.json). Use spaces between each CLI option and its value (shown explicitly by `--help`). Training stays fresh50k,global132pairs264observations,AdamW weight decay7e-5,1000step LR warmup/cosine to0,save5k/keep3. Injection starts5k, accepts only same-run causal finite-demand entries within6500steps, with GT fallback. Set `CAMERA_PREVIOUS_QUOTA_PROFILE`/`CAMERA_PREVIOUS_CONSUMER_CAP_FILE` to the provided cap50 examples to match the admitted run. Sample feedback configurations are under [Ravenna configs](../ravenna-gr00t/configs/). The lead2 shards and batch256 are the measured GR00T/H200 producer example, not a promise about other VLM memory. Existing producer batching, causal generation and namespace checks are shared.

Inference and evaluation load the same shared head, normalization, calibration and native processor as training. Old native-decoder checkpoints are rejected by the new native model type instead of silently initializing a different head. Historical profiles and prior Git commits remain available. This publication does not restart or change any already-running H200 training. Tests cover tiny real VLM+DiT backward, prefix retention, derivative boundary gradients, strict loading, save/reload, camera packing and source parity; full-size GPU throughput/physical success requires separate validation.

## Train on the ScaleGen Ravenna collection

See the [Ravenna experiment](../../experiments/ravenna-gr00t/README.md) for configuration,
data preparation, checkpoint reuse, and launch commands. The Ravenna entry point is `scripts/ravenna.sh`.
