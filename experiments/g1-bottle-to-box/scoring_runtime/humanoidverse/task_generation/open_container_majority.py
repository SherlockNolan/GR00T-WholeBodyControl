"""Explicit owner-selected majority placement; never a default gate relaxation.

Reuse actual MJCF mesh vertices, shared polygon clipping and the shared physical
support/release/stability gate. No simulation step or state/reference mutation.
"""

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from .containment_regions import _rigid_body_group, released_supported_stability
from .drawer_asset_collision import _clip

SCHEMA = "g1_open_container_majority_xy_v1"


def projected_fraction(points, lower, upper):
    """Convex projected visible footprint / declared container opening area."""
    xy = np.unique(np.asarray(points, dtype=float)[:, :2], axis=0)
    if len(xy) < 3 or not np.isfinite(xy).all():
        raise ValueError("Invalid visible footprint")
    hull = ConvexHull(xy)
    polygon = list(xy[hull.vertices])
    for axis, bound, sign in (
        (0, lower[0], 1),
        (0, upper[0], -1),
        (1, lower[1], 1),
        (1, upper[1], -1),
    ):
        if not polygon:
            return 0.0
        polygon = _clip(polygon, axis, float(bound), sign)
    p = np.asarray(polygon)
    area = (
        0.0
        if len(p) < 3
        else abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))) / 2
    )
    return float(np.clip(area / hull.volume, 0, 1))


def visible_points_local(model, data, object_id):
    group = _rigid_body_group(model, object_id)
    points = []
    for geom in range(model.ngeom):
        if int(model.geom_bodyid[geom]) not in group or model.geom_rgba[geom, 3] <= 0:
            continue
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError("This explicit profile requires visible mesh geometry")
        mid = int(model.geom_dataid[geom])
        start = int(model.mesh_vertadr[mid])
        n = int(model.mesh_vertnum[mid])
        world = (
            model.mesh_vert[start : start + n] @ data.geom_xmat[geom].reshape(3, 3).T
            + data.geom_xpos[geom]
        )
        points.append((world - data.xpos[object_id]) @ data.xmat[object_id].reshape(3, 3))
    if not points:
        raise ValueError("Visible payload geometry unavailable")
    return np.concatenate(points)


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
