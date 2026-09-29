# Query loss adaptation and predicted previous40

Implemented on 2026-09-29. Entry point:

`finetune_g1_spatial_receding_v2_temporal3_absolute_previous40_query_feedback.sh`

This entry keeps the dense action head and action/observation ABI. It adds no model parameters or inference operations. Recovery demonstrations and RL are outside this change. Existing launchers retain their previous behavior, so historical experiments remain reproducible.

## Query loss sampling

Each training query pair has a deterministic int64 identity derived from the dataset metadata fingerprint, loader episode index, and starting query index. IDs are attached after preprocessing so FP32/BF16 cannot round them. Adjacent-query consistency remains paired; both queries receive the same sampling-unit identity.

Priority is a detached, per-query physical reconstruction loss: squared position, quaternion angle, wrist, and finger errors are normalized by their unit tolerances. The mean is combined with the mean of the largest 10% of valid component/time errors. The same rule applies to every component and every query; there are no selected task IDs, hands, feet, stages, or event windows. Endpoint loss is corrected for remaining diffusion time, with a 0.05 floor to avoid amplification at the clean endpoint. This score is distinct from the scalar total training objective and from the old averaged physical-quality score.

The trainer updates query EMA priorities every 500 optimizer steps (EMA 0.9), with weights clipped to 0.5–4.0. Unseen queries have weight 1. Sampling combines 30% of the existing dataset prior with 70% loss priority. It adjusts both dataset/shard selection and draws inside each shard; large-loss datasets are no longer confined to their old fixed exposure.

A shared immutable schedule revision is atomically published for each seed/epoch. All ranks/workers use that revision without invoking distributed collectives inside dataloader workers. The schedule contains 128 shards by default, rather than keeping 100,000 shard choices fixed through the whole run. It must contain at least `world_size * dataloader_num_workers` entries. Weight changes become effective at the next schedule revision.

Cumulative realized query exposure and EMA loss are saved in the importance JSON, including a final flush at training end. Resumes reject incompatible legacy progress-group state or a different query catalog. Use a new state path for a new experiment.

## Predicted previous branch

`build_predicted_previous_cache.py` runs a frozen checkpoint on complete consecutive expert observation sequences. Query0 has no previous. Every subsequent previous40 comes exclusively from the preceding model prediction's rows20:60, transformed into the current query coordinate system. No future ground-truth action enters the prediction condition. Ground-truth image/state observations remain in use; this branch teaches correction of erroneous previous, not recovery from autonomous physical state deviations.

Caches store physical FP32 actions, availability, validity masks and dataset identity. Their model/checkpoint, seed, denoising settings and generator identity are recorded. Each episode is committed atomically before manifest publication. Training can use complete cached episodes while other episodes are generated. Uniformly shuffled episodes are interleaved across supplied datasets, with no hand-selected interaction phases.

Both members of a training pair select the same cached/teacher branch. Predictions are constant tensors, so gradients do not propagate through generation. Cached predictions are not subjected to additional synthetic noise/dropout. The teacher branch retains its clean/noise/dropout mix.

The maximum predicted-previous branch probability is 0.18, ramped from 0 over 5,000 optimizer steps using the importance-state step. Its actual fraction also depends on cache coverage, which is logged alongside the observed predicted/noisy/dropout fractions. Missing uncommitted episodes use teacher previous; a committed but missing, malformed or mismatched episode raises an error.

The generator optionally watches an output directory for completed newer checkpoints. It checks trainer state, indexed weight files and processor presence before refreshing. It is an independent inference workload: it consumes compute/storage, and throughput alongside training has not been benchmarked. Resource admission must follow the server guard and existing GPU ownership rules.

## Training-demand mode for larger datasets

Full-episode coverage is not required when the training set grows. Opt into
demand mode by setting `G1_SPATIAL_FEEDBACK_REQUESTS` to a run-specific shared
directory in the training process and passing the same directory as
`--requests-path` to the rolling generator. Data-loader workers publish their
*actual frozen upcoming query draws* (current and next shards). The generator
prioritizes requested episode prefixes by deadline and sampled-query mass;
it does not walk the full dataset. The two adjacent queries of a pair use one
cache/teacher decision.

```bash
export G1_SPATIAL_FEEDBACK_REQUESTS="$RUN_DIR/feedback_requests"
export G1_SPATIAL_FEEDBACK_FRACTION=0.18
export G1_SPATIAL_FEEDBACK_PREFETCH_MARGIN=0.10
export G1_SPATIAL_FEEDBACK_LOOKAHEAD_STEPS=500
export G1_SPATIAL_FEEDBACK_MAX_AGE=6500
# Then launch finetune_g1_spatial_receding_v2_temporal3_absolute_previous40_query_feedback.sh.

python examples/G1Spatial/build_predicted_previous_cache.py \
  --rolling --bootstrap-step-zero --requests-path "$G1_SPATIAL_FEEDBACK_REQUESTS" \
  --model-path "$BOOTSTRAP_CHECKPOINT" --watch-checkpoints "$TRAIN_OUTPUT" \
  --dataset-path "$DATASET_A" --dataset-path "$DATASET_B" \
  --output "$FEEDBACK_CACHE" --batch-size 64 --refresh-episodes 64
```

Supply *all* training datasets as `--dataset-path`. Start the generator before
training and wait for its manifest, which may initially contain no episodes;
the trainer can fall back to teacher previous until requested prefixes arrive.
When requests are enabled, the training entry disables shard-time cache
injection and uses only trainer-side late binding. This is necessary because a
partially generated episode is valid only through its committed query index.

The actual predicted-previous target ramps from zero to 0.18 over 5,000
optimizer steps. Workers prefetch the target 500 steps ahead plus a 0.10
query-mass margin, capped at one, to absorb generation latency and per-batch
sampling variation. Entries from the preceding checkpoint remain usable for
at most 6,500 training steps while a new checkpoint's requested prefixes are
generated; older entries fall back to teacher previous. These defaults are
configurable. Track `metric/previous/cache_coverage`,
`metric/previous/predicted_fraction`, and `metric/previous/cache_age_steps`:
generation is keeping up only if predicted fraction follows its ramped target
and cache age stays within the configured limit. Raw generator query/s need
not equal training query exposures/s, because cached queries are reused.

## Previous noise

Defaults for teacher previous are increased by 1.5x:

| Component | Old std / clip | New std / clip |
|---|---|---|
| Position | 0.02 / 0.06 m | 0.03 / 0.09 m |
| Rotation | 0.05 / 0.15 rad | 0.075 / 0.225 rad |
| Wrist | 0.02 / 0.06 rad | 0.03 / 0.09 rad |
| Finger | 0.03 / 0.10 rad | 0.045 / 0.15 rad |

All settings are configurable. The default teacher mixture remains 70% noisy, 20% clean, 10% dropout; these proportions apply within the teacher branch.

## Usage

Build a bootstrap cache from a compatible dense absolute-previous40 checkpoint, supplying every training dataset:

```bash
python examples/G1Spatial/build_predicted_previous_cache.py \
  --model-path "$BOOTSTRAP_CHECKPOINT" \
  --dataset-path "$DATASET_A" --dataset-path "$DATASET_B" \
  --output "$FEEDBACK_CACHE" \
  --bootstrap-step-zero \
  --watch-checkpoints "$TRAIN_OUTPUT"
```

Use `--bootstrap-step-zero` only when the bootstrap checkpoint belongs to an
older run. It assigns that checkpoint a cache freshness rank of zero while
loading its actual weights, so a newly trained checkpoint at step 5,000 can
refresh episodes even if the older run's checkpoint was step 60,000.

Select the process's permitted GPU and offline model environment before launching. This generator can continue asynchronously. Wait for the first committed manifest before training. Monitor cache coverage; a small bootstrap cache does not mean 35% of training queries already use predicted previous.

Then invoke the new training entry with the ordinary training variables and these extra paths:

```bash
G1_SPATIAL_PREDICTED_PREVIOUS_CACHE="$FEEDBACK_CACHE" \
G1_SPATIAL_IMPORTANCE_STATE_PATH="$TRAIN_OUTPUT/query_importance.json" \
bash examples/G1Spatial/finetune_g1_spatial_receding_v2_temporal3_absolute_previous40_query_feedback.sh
```

## Verification completed

- Six CPU regression tests: query IDs survive collation; immutable multiworker schedule revision; noise/mask/local-loss priority behavior; high-loss dataset exposure increases; final exposure flush; physical feedback cache identity/shape checks.
- The actual six-dataset sampler constructed successfully: 129,224 query pairs, a 128-shard schedule, and a matching query catalog.
- H200 canary generated one complete episode for each of six actual training datasets (653 total predicted queries).
- All six datasets passed real paired model forward with cached previous and stronger synthetic-noise teacher previous. int64 identities were preserved. Cached branches received neither extra noise nor dropout.
- One paired backward passed finite-gradient checks. No optimizer step was performed, and no new production training was launched.
- The isolated remote source preserves the existing remote model precision fixes:
  `/mnt/workspace/users/dtc/3d-vla/vla-work/code_snapshots/Isaac-GR00T-spatial-g1_query_feedback_20260929`.
- Canary report: `/mnt/workspace/users/dtc/3d-vla/vla-work/experiments/query_feedback_20260929/training_canary.json`.
- The canary cache covers only one episode per dataset; production cache generation and a full distributed training run remain necessary to measure training speed and closed-loop improvement.
