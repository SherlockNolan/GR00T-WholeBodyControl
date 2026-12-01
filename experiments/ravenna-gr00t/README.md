# Ravenna GR00T SpatialVLA

Fine-tune GR00T N1.7 on ScaleGen's Ravenna lamp-to-tray demonstrations. The
default experiment uses the monocular `groot_ego_view` camera, 128 global query
pairs, and eight GPUs. It trains for 50,000 steps and saves every 5,000 steps.

## Configuration

The launcher reads [default.toml](configs/default.toml). Set `RAVENNA_CONFIG` to
select a different variant. Environment settings such as `GLOBAL_PAIRS`,
`DATA_WORKERS` and `SAVE_STEPS` override TOML values. Explicit trainer flags
are passed last. A positional GPU list overrides `GPU_IDS`. The [quota
profile](configs/quota_profile.json) and [consumer cap](configs/consumer_cap.json)
enable same-Run model feedback from step 5,000 with a 50% consumer cap. The learner uses
expert references for pairs without usable predictions for both queries. If you run
the optional producer, use the same `CAMERA_PREVIOUS_QUOTA_PROFILE` as the learner.

Run from the repository root with the project Python 3.12 environment and the
installed SpatialVLA package. The `ravenna` uv extra supplies SwanLab. Ensure the local GR00T and Cosmos model
directories are available and already have the processor and model files. When
using a proxy for other services, include `swanlab.cn,.swanlab.cn` in `NO_PROXY`
and `no_proxy` to keep SwanLab direct.

```bash
export COLLECTION_DIR=/path/to/ravenna-2000
export PACKED_DIR=/path/to/ravenna-2000-spatial
export BASE_MODEL_DIR=/path/to/GR00T-N1.7-3B
export COSMOS_MODEL_DIR=/path/to/Cosmos-Reason2-2B
bash scripts/ravenna.sh run
```

On the current host these paths default to the shared `DATASET/ScaleGen` and
`models` directories beside `code/`. You can link the shared ScaleGen data
directory to `datasets` in the checkout. Use `SCALEGEN_ROOT` for a different
ScaleGen checkout and `SCALEGEN_PYTHON` for its Python environment if separate.
The packer needs MuJoCo, FFmpeg and FFprobe.

## Data and training stages

```bash
bash scripts/ravenna.sh pack "$COLLECTION_DIR" "$PACKED_DIR"
bash scripts/ravenna.sh prepare "$PACKED_DIR" "$RUN_DIR"
bash scripts/ravenna.sh train "$PACKED_DIR" "$RUN_DIR" "$BASE_MODEL_DIR"
```

Use absolute paths for the staged commands. The packer matches each RGB stream
to the physical replay, center-crops genuine exposures to 320×320, keeps their
timestamps and builds query pairs. The default 5% holdout is stratified by lamp
and tray counts and excludes whole episodes from training. Preparation
validates and caches training geometry and fits normalization on the training
split. It also decodes the distinct source RGB frames used by those queries and
their image history into a shared uint8 cache at `$PACKED_DIR/decoded_rgb`.
Training memory-maps frames by their original indices and applies the same
augmentations. The separate `manifest.val.jsonl` belongs to evaluation.

For an existing prepared Run, build just the RGB cache with the same packed
dataset. Preparation can resume from entries already written. The trainer
automatically uses the completed cache and records its path with the Run.

```bash
RGB_CACHE_WORKERS=8 bash scripts/ravenna.sh prepare-rgb "$PACKED_DIR"
```

Set `DATA_WORKERS` to enable per-rank prefetch. On hosts with small
`/dev/shm`, set `RAVENNA_WORKER_IPC_LIB` to the local `psi0_ram_ipc.so`
compatibility library before launching the trainer. The launcher creates a
private IPC directory and preloads the library in the training processes.

To reuse the cache and normalization in a new Run, set `PREPARED_FROM`. The new
Run links to the prepared geometry and copies the small calibration and
normalization files. For full-state resume, pass an explicit checkpoint and use
the same GPU count as the source Run.

```bash
PREPARED_FROM="$SOURCE_RUN" bash scripts/ravenna.sh run \
  --resume-from-checkpoint "$SOURCE_RUN/checkpoint-10000"
```

## Output and evaluation

The default output is `outputs/ravenna-gr00t/<UTC timestamp>_seed42_<8 hex>/`.
`OUTPUT_ROOT` changes only the root and `RUN_DIR` selects an explicit directory.
The Run records effective arguments in `config.yaml`, provenance in
`metadata.json`, terminal output in `logs/pipeline.log` and training metrics in
`metrics/training.jsonl`. The trainer saves native `checkpoint-*` directories at
the Run root and retains the last three. SwanLab uses English panel names and
stores local logs in `metrics/swanlab/`. Set `WANDB_MODE=online` or `offline`
to use W&B as an additional tracker.

### Monocular closed-loop evaluation with Isaac Sim RTX

Run one episode from `manifest.val.jsonl` with the matching raw collection and a
saved SpatialVLA checkpoint. Use the ScaleGen MuJoCo environment with the V2 ONNX
tracker and a separate Isaac Sim 6 environment with Replicator, working Vulkan,
and ScaleGen's NVIDIA MDL material directory. Pass the tracker with its associated
training config. Keep the same evaluation tracker across checkpoint comparisons.

```bash
bash scripts/ravenna.sh eval \
  --checkpoint "$RUN_DIR/checkpoint-10000" \
  --collection "$COLLECTION_DIR" --packed "$PACKED_DIR" \
  --scalegen "$SCALEGEN_ROOT" --scalegen-python "$SCALEGEN_PYTHON" \
  --isaac-python "$ISAAC_PYTHON" --render-materials "$NVIDIA_MDL_MATERIALS" \
  --lowlevel "$RAVENNA_LOWLEVEL_ONNX" --cosmos "$COSMOS_MODEL_DIR" \
  --episode episode_001910 --gpu 7 --duration 90
```

ScaleGen advances the physics and streams live geometry and camera transforms to
Isaac Sim RTX RealTimePathTracing. The renderer reuses Ravenna's scene setup and
the selected episode's appearance seed. The runner verifies the saved monocular
intrinsics and torso mount, renders `groot_ego_view` at 640×480 and 10 FPS in
simulation time, and applies the calibrated 320×320 crop for the policy.
ScaleGen's physical scorer checks the terminal lamp-in-tray conditions from the
actual rollout. Each run under `outputs/_checks/` contains the two runtime logs,
the first Isaac RGB frame, a physical replay, GPU samples, and the score.

By default Kit uses the same device index as `--gpu`. Set
`--render-device-index` when the Vulkan device order differs from the CUDA
device order.

### Asynchronous checkpoint evaluation

```bash
bash scripts/ravenna.sh eval-watch \
  --run-dir "$RUN_DIR" --collection "$COLLECTION_DIR" --packed "$PACKED_DIR" \
  --scalegen "$SCALEGEN_ROOT" --scalegen-python "$SCALEGEN_PYTHON" \
  --isaac-python "$ISAAC_PYTHON" --render-materials "$NVIDIA_MDL_MATERIALS" \
  --lowlevel "$RAVENNA_LOWLEVEL_ONNX" --cosmos "$COSMOS_MODEL_DIR" \
  --gpus 0 1 2 3 4 5 6 7 --envs-per-gpu 2 --rollouts-per-env 8 \
  --min-step 10000 --swanlab-run-url "$SWANLAB_RUN_URL"
```

The watcher begins after the trainer finishes writing a checkpoint. It keeps
the inference files available through trainer retention and verifies the
configured 14490 or 53000 tracker using the hashes in ScaleGen's
`docs/checkpoints.md`.

Each GPU loads one checkpoint and serves two independent MuJoCo environments.
Each environment has its own Isaac renderer and policy random stream. Each
environment runs eight different held-out scenes for 128 total rollouts. The
suite covers all 99 held-out scenes and includes 29 additional seeded rollouts.
Two rollouts of the same physical scene run at different times. Checkpoints
use the same scene and seed pairs so their scores can be compared.

The watcher saves each completed rollout and retries infrastructure failures.
An invalid policy action counts as a failed rollout.
The suite, queue status and results live in
`outputs/ravenna-eval/<training-run-id>/`. The GPU memory monitor stops
evaluation if an active card drops below `--min-free-mib`.

After all scenes finish, the watcher writes
`metrics/evaluation/closed_loop-<step>.json` inside the training Run so the
existing SwanLab callback can log the score under **Closed-Loop Task
Performance**. The panel includes the score across all rollouts and the score
with each physical scene counted once. With `--swanlab-run-url`, the watcher
also sends results that arrive after training finishes to the same SwanLab run.
