# One GR00T Spatial DiT with three vision-language backbones

The active entry is `workspace_ops/reference_spatial`. GR00T, Psi0 and Pi0.5 use the exact same `g1_reference_spatial.rtc_shared.reference.ReferenceSpatialActionHead` class, AlternateVLDiT, action encoder, state conditioner, Spatial decoder, RTC flow integration and objective. Only the frozen VLM, its native image/token processing and an optional external feature-width bridge differ. Psi0 ActionTransformer and Pi0.5 action-expert weights are not used. The native Gemma implementation remains only inside Pi0.5's frozen VLM.

Default head:32 DiT blocks,32heads×48dimensions (1536token width),1024output width, common2048 VLM feature width and4VLM self-attention blocks. Ten state tokens plus45 action tokens; no extra previous tokens. Previous and generated actions share the action encoder. Head-only optimization retains the historical frozen unused state_encoder. All3 initialize from the same GR00T action-head checkpoint and an isolated CPU seed42 for new adapters. Missing/incompatible DiT trunk weights are rejected.

Input state10×62 every20ms; RGB3 genuine historical exposures at−0.6/−0.3/0s, each320×320, mono or stereo. Dataset sampling may use every recorded10Hz exposure. No repeated frames are fabricated as genuine history. External image/camera geometry and state/action packing are common; Pi0.5 keeps its native224 encoder resize internally. Anchor:measured camera XY and optical-forward heading,world Z origin0. Output45×62 at20ms, query period0.3s,4flow integration steps. Aligned previous30 is old[15:45], reexpressed through world coordinates into the current measured anchor; predictions never redefine that anchor.

The only supervision trajectory is a detached reference. Actual valid RTC ticks0–14 are fixed boundary context. GT rows use the GT suffix. Causal model-previous rows follow previous at15 and smoothly transition by quintic/SO3 interpolation to GT at29;30–44 remain GT. Previous receives no artificial noise or dropout. Current measured-history walk, wrist/finger sensing noise, state dropout and photometric augmentation retain the admitted settings. Flow latent noise remains distinct from previous/state augmentation.

Primary loss is `8.5*(XYZ+.25*same-tick-pair-XYZ)+SO3_flow+.1*SO3_endpoint+4*wrist+finger`, using the same reference and suffix mask. Relative quaternion-increment supervision is disabled to avoid duplicating angular-velocity tracking. All temporal terms compare generated motion with that SAME reference:position velocity/acceleration and SO3 increment velocity/acceleration, plus one optional tiny self-acceleration regularizer on XYZ and wrists (not fingers). Coefficients/scales are explicit in `rtc_native_config.json`; defaults retain.002/.001 velocity/acceleration weights, angular scales.35rad/s and3.5rad/s², and self weight5e-8.

Backward stencils score endpoints15–44 but retain actual RTC13/14 as context. Thus velocity14→15, acceleration13/14→15 and14/15→16 are included. Prefix values/labels never receive gradients. Unknown prefix context and holes are skipped rather than bridged. There is no cross-query prediction agreement objective, previous-only competing target, special seam loss or seam-specific weight curve. Pair batching/shared flow t remain only for the existing sampler/cache protocol and132pairs/264observations.

All temporal terms share ONE schedule (2000step warmup,8000step smooth ramp) and ONE detached budget: `temporal/(primary+temporal)<=0.20`. The coefficient is detached so clipping does not cancel the temporal gradient. This is a final-total cap, unlike the previous cross-query cap relative to primary. Raw and actual optimized contributions are logged separately as `loss/temporal/*_raw`, `*_weighted` and `metric/temporal/fraction`.

Use the repository's existing environment; additional common-head dependencies are in `requirements.txt`. Psi0 uses Qwen3-VL-compatible Transformers; Pi0.5 retains its existing native Transformers environment. No model, training data or environment is bundled.

```bash
P=workspace_ops/reference_spatial
python "$P/train.py" --prepare-only --manifest /data/manifest.jsonl --calibration /data/camera_parameters.json --output /runs/new
# GR00T: --base-model is the shared GR00T pretrained checkpoint.
# Psi0/Pi0.5: --base-model is the native VLM/policy checkpoint; also supply
# --action-head-base /models/same-gr00t-base --processor-path /models/native-processor
# Psi0 additionally supplies --vlm-config /models/qwen3-vl/config.json.
torchrun --standalone --nproc-per-node=5 "$P/train.py" --manifest /data/manifest.jsonl --calibration /data/camera_parameters.json --base-model /models/base --output /runs/new --camera-spatial --global-batch-size 132 --max-steps 50000 --learning-rate 2e-5 --save-steps 5000
python "$P/serve.py" --model-path /runs/new/checkpoint-50000 --host 127.0.0.1 --port 7967
```

The default VLM comes from `backbone.json`. Use spaces between each CLI option and its value (shown explicitly by `--help`). Training stays fresh50k,global132pairs264observations,AdamW weight decay7e-5,1000step LR warmup/cosine to0,save5k/keep3. Injection starts5k, accepts only same-run causal finite-demand entries within6500steps, with GT fallback. Set `CAMERA_PREVIOUS_QUOTA_PROFILE`/`CAMERA_PREVIOUS_CONSUMER_CAP_FILE` to the provided cap50 examples to match the admitted run; lead2 shards and batch256 are the measured GR00T/H200 producer example, not a promise about other VLM memory. Existing producer batching, causal generation and namespace checks are shared.

Inference and evaluation load the same shared head, normalization, calibration and native processor as training. Old native-decoder checkpoints are rejected by the new native model type instead of silently initializing a different head. Historical profiles and prior Git commits remain available. This publication does not restart or change any already-running H200 training. Tests cover tiny real VLM+DiT backward, prefix retention, derivative boundary gradients, strict loading, save/reload, camera packing and source parity; full-size GPU throughput/physical success requires separate validation.

## Train on the ScaleGen Ravenna collection

On the Ravenna host, `bash workspace_ops/reference_spatial/train_ravenna_local.sh`
starts conversion, CPU preparation and training in order. Each launch without a
`RUN_DIR` creates `outputs/ravenna-gr00t/<UTC timestamp>_seed42_<8 hex>/` under this
checkout. The pipeline log is `logs/pipeline.log` and native `checkpoint-*` directories
are at the run root. Select an existing run explicitly with `RUN_DIR` when rerunning
its preparation stage.

For SwanLab logging, start the local launcher with `WANDB_MODE=disabled` and
pass `--swanlab-project spatialvla-ravenna --swanlab-run <run_name>`.
Use `--logging-steps 1` for per-step training metrics. The launcher places the
SwanLab files in `metrics/swanlab/` within the run by default.

The SwanLab callback groups metrics into closed-loop task scores, offline action
quality, optimization, RTC feedback, and performance. The run also keeps
`metrics/training.jsonl` and its complete terminal log. Publish real evaluation
results as flat numeric JSON in `metrics/evaluation/offline_action-<step>.json`
or `metrics/evaluation/closed_loop-<step>.json`. Name each file for the evaluated
checkpoint step and replace it atomically once the separate evaluator finishes.
The callback uploads available results at their checkpoint steps during training.

Supply the root of the downloaded collection from BOS, including `dataset_manifest.json`, `rollouts/`, and `rendered/`. Set `SPATIAL_ROOT` and `SCALEGEN_ROOT` to the corresponding checkout paths on the training host. Use the ScaleGen Python environment for conversion and the SpatialVLA training environment for preparation and launch.

```bash
P="$SPATIAL_ROOT/workspace_ops/reference_spatial"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$P" \
  "$SCALEGEN_ROOT/.venv/bin/python" -m scalegen.tools.pack_ravenna_spatial \
    --collection "$COLLECTION_DIR" --output "$PACKED_DIR" --workers 4

SPATIAL_PYTHON="$SPATIAL_ROOT/.venv/bin/python" \
  bash "$P/train_ravenna.sh" prepare "$PACKED_DIR" "$RUN_DIR"

SPATIAL_PYTHON="$SPATIAL_ROOT/.venv/bin/python" GLOBAL_PAIRS=32 MAX_STEPS=50000 \
  bash "$P/train_ravenna.sh" train "$PACKED_DIR" "$RUN_DIR" "$BASE_MODEL_DIR"
```

The converter matches each video and camera stream to a verified replay, remaps the original digua paths to the downloaded collection root, and writes a separate portable training view. It center-crops genuine 10 Hz exposures to 320×320 and preserves their timestamps. The query grid is spaced by 0.3 s, with complete histories and 45-tick labels. Use `--limit 8` with a separate output directory for a quick input check.

The default holdout is 5% of whole episodes, stratified by lamp and tray counts, with seed 42. The `prepare` command caches every training query and fits normalization on the training split. `manifest.val.jsonl` is held for separate evaluation. The native trainer's default augmentation and RTC objective are enabled. Its feedback directory is local to the run. The launcher uses the expert previous chunk when no causal model-previous prediction is available. The optional `produce_fast_previous.py` sidecar needs its own measured GPU budget and the same run and prepared manifest.

Dataset validation runs during conversion and preparation. The converter checks
RGB decoding and geometry before publishing the split manifests. Preparation
checks and caches every training query. Training consumes the prepared manifest
and normalization statistics directly.

For a fresh learner, set `BASE_MODEL_DIR` to a compatible local GR00T N1.7 base checkpoint with its processor files. The launcher defaults to GPU 0–7 and 50,000 steps. With 32 global query pairs, each of eight ranks gets four pairs (eight image-history observations). Pass a comma-separated GPU list after `BASE_MODEL_DIR` to select other devices or run a smaller benchmark.

The launcher checks W&B credentials once before starting DDP. Set `WANDB_PROJECT` (default `spatialvla-ravenna`), `WANDB_NAME`, and optionally `WANDB_ENTITY`. It uses `WANDB_API_KEY` or an existing netrc login and switches to offline when the API check fails or times out. Use `WANDB_MODE=offline` to force offline without a probe. Rank zero writes the metrics under the run directory. If W&B initialization or logging fails, the trainer also has `wandb_metrics.jsonl`. Sync an offline W&B run later with `wandb sync "$RUN_DIR/wandb/offline-run-..."`.
