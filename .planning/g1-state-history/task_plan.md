# G1 State History Injection Plan

## Goal
Add a lightweight historical G1 state condition path for the spatial GR00T fine-tuning setup.

## Scope
- Use GR00T state history sampling rather than changing the rollout action schema.
- Keep action head grouping and quaternion projection behavior unchanged.
- Prefer a small temporal conditioner over strict replication of the low-level actor observation layout.

## Phases
- [complete] Inspect existing state history, modality config, and conditioner code.
- [complete] Implement historical state sampling/config wiring.
- [complete] Update G1 spatial conditioner to encode `[B, H, condition_dim]`.
- [complete] Update smoke tests and README notes.
- [complete] Run focused smoke tests.
- [complete] Replace flat state conditioner with structured state-token Transformer.
- [complete] Re-run smoke tests after structured-token conditioner change.
- [complete] Simplify state conditioning to per-frame state tokens in the main DiT sequence.

## Decisions
- Historical state is useful, but exact low-level obs alignment is not required.
- Use `state.delta_indices` as the data-side history sampling mechanism when possible.
- Default G1 state history is 5 frames with `[-4,-3,-2,-1,0]`.
- Keep the external condition slice `[B,H,122]`, but feed it to DiT as H projected state tokens.
