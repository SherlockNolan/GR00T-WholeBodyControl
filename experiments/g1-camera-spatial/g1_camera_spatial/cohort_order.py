"""Keep a finite native episode/phase batch continuous across service slices."""


def prioritize_cohort(cache, lanes, batch_size):
    if getattr(cache, "_cohort_checkpoint", None) != cache.checkpoint:
        cache._cohort_checkpoint = cache.checkpoint
        cache._service_cohort = []

    def key(lane):
        return lane["ep"], lane["tick"] % 3

    present = {key(lane) for lane in lanes}
    active = [k for k in cache._service_cohort if k in present][:batch_size]
    known = set(active)
    for lane in lanes:
        k = key(lane)
        if len(active) >= batch_size:
            break
        if k not in known:
            active.append(k)
            known.add(k)
    cache._service_cohort = active
    rank = {k: i for i, k in enumerate(active)}
    # Remaining requests retain their original native demand order.
    return sorted(lanes, key=lambda lane: rank.get(key(lane), len(rank)))
