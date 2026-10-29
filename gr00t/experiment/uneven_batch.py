"""Explicit DDP-only uneven batches that preserve an exact global pair count."""


def rank_batch_size(global_pairs, world_size, rank):
    if not (global_pairs >= world_size > 0 and 0 <= rank < world_size):
        raise ValueError("Invalid global batch/world/rank")
    base, extra = divmod(global_pairs, world_size)
    return base + int(rank < extra)


def ddp_mean_weight(global_pairs, world_size, rank):
    # DDP averages rank gradients; restore the per-query global mean.
    return world_size * rank_batch_size(global_pairs, world_size, rank) / global_pairs
