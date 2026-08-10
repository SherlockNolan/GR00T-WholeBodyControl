# Findings

## Initial Findings
- Current G1 spatial conditioner only consumes `state_history[:, -1, :]`, so it ignores available state history.
- G1 meaningful condition state is still the first 122 dimensions: `proprio(78) + local_key_rot(24) + extra_control(20)`.
- GR00T N1.7 model already flattens `[B, state_history_length, max_state_dim]` for the base state encoder.
- The G1 modality currently uses `state.delta_indices=[0]`, so training samples a single state frame.
- `ShardedSingleStepDataset.extract_step_data` can clamp history indices only when `allow_padding=True`; this avoids negative `.iloc` history indices at episode starts.
