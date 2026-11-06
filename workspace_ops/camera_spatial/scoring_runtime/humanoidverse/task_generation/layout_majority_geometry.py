"""Same majority/support/release/stability gates in the physical opening frame.

Only the geometry coordinate transform changes for a rotated/moved static bin.
"""

import mujoco

from humanoidverse.task_generation.open_container_majority import (
    SCHEMA,
    projected_fraction,
    released_supported_stability,
    visible_points_local,
)


def evaluate_majority(
    *,
    model,
    data,
    replay_qpos,
    object_body,
    container_body,
    lower,
    upper,
    minimum_fraction=0.5,
    window=51,
    maximum_displacement=0.01,
    tolerance_m=0.01,
    opening_body=None,
):
    if not 0.5 <= minimum_fraction < 1 or window < 2 or not 0 < maximum_displacement <= 0.02:
        raise ValueError("Invalid majority profile")
    object_id = model.body(object_body).id
    local = visible_points_local(model, data, object_id)
    points = local @ data.xmat[object_id].reshape(3, 3).T + data.xpos[object_id]
    state = released_supported_stability(
        model=model,
        data=data,
        replay_qpos=replay_qpos,
        points_world=points,
        object_id=object_id,
        support_bodies=[container_body],
        window=window,
        maximum_displacement=maximum_displacement,
    )
    probe = mujoco.MjData(model)
    fractions = []
    vertical = []
    for row in replay_qpos[-window::5]:
        probe.qpos[:] = row
        mujoco.mj_forward(model, probe)
        p = local @ probe.xmat[object_id].reshape(3, 3).T + probe.xpos[object_id]
        if opening_body is not None:
            bid = model.body(opening_body).id
            p = (p - probe.xpos[bid]) @ probe.xmat[bid].reshape(3, 3)
        fractions.append(projected_fraction(p, lower, upper))
        vertical.append(bool(lower[2] - tolerance_m <= p[:, 2].min() <= upper[2] + tolerance_m))
    minimum = min(fractions)
    geometry = minimum > minimum_fraction + 1e-9 and all(vertical)
    return dict(
        schema=SCHEMA,
        passed=bool(geometry and state["released_and_supported"] and state["stable"]),
        geometry_passed=bool(geometry),
        minimum_projected_area_fraction=minimum,
        terminal_projected_area_fraction=fractions[-1],
        required_fraction_strictly_greater_than=minimum_fraction,
        metric="convex hull of actual visible mesh XY projection, clipped to unchanged opening; no AABB corners",
        open_top=True,
        geometry_samples=len(fractions),
        **state,
    )
