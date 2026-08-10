# Progress

## 2026-08-07
- Created scoped plan for adding non-strict G1 historical state injection.
- Updated G1 modality defaults to sample five state frames.
- Updated G1 spatial conditioner to accept `[B, H, 122]` and pool it with a temporal mixer.
- Updated checkpoint mismatch handling for the wider historical state encoder.
- Documented the state history contract in the G1 Spatial README.
- First benchmark attempt used unsupported `--dtype fp32`; will rerun with `--dtype float32`.
- Updated synthetic action-head benchmark to construct `[B, H, state_dim]` states.
- Passed py_compile for changed G1 spatial files.
- Passed structured decoder smoke with `condition_shape=[2,5,122]`.
- Passed tiny CPU action-head benchmark with `state_history_length=5`.
- Passed training forward smoke with `[B,5,132]` state input and physics terms.
- Started replacing the flat historical state conditioner with a structured token Transformer.
- Implemented 13-token structured G1 state conditioner and documented it.
- Re-ran py_compile, structured smoke, tiny action-head benchmark, and training forward smoke after the structured-token conditioner change; all passed.
- Simplified G1 conditioning again per user feedback: each history frame now becomes one DiT state token, removing the separate slot/temporal pre-DiT attention block.
- Passed py_compile, conditioner smoke, tiny action-head benchmark, and training forward smoke for the simplified per-frame state-token design.
