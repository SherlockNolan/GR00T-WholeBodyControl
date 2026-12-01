"""Read-only convex cavity unions for articulated containers.

Hull geoms describe cavity envelopes, never physics collision replacements.
Only explicitly declared, physically supported and released placements qualify.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial import ConvexHull


def _rigid_body_group(model, root):
    """Include fixed asset wrappers without absorbing articulated children."""
    bodies = {int(root)}
    for body in range(int(root) + 1, model.nbody):
        if int(model.body_parentid[body]) in bodies and model.body_jntnum[body] == 0:
            bodies.add(body)
    return bodies


def drawer_cavity_profile():
    return {
        "schema": "g1_supported_cavity_union_v1",
        "mesh_geoms": ["composite_drawer_lid_00_visual"],
        "support_bodies": ["composite_drawer_body", "task10_trash_drawer"],
        "terminal_window_frames": 51,
        "maximum_point_displacement_m": 0.005,
    }


def supported_cavity_union(
    *, model, data, replay_qpos, points_world, primary_inside, object_id, profile, tolerance_m
):
    expected = {
        "schema",
        "mesh_geoms",
        "support_bodies",
        "terminal_window_frames",
        "maximum_point_displacement_m",
    }
    if set(profile) != expected or profile["schema"] != "g1_supported_cavity_union_v1":
        raise ValueError("Unsupported/malformed supported cavity union profile")
    if any(
        not isinstance(profile[k], list)
        or not profile[k]
        or any(not isinstance(name, str) or not name for name in profile[k])
        for k in ("mesh_geoms", "support_bodies")
    ):
        raise ValueError("Cavity union requires mesh regions and support bodies")
    window = profile["terminal_window_frames"]
    maximum_displacement = float(profile["maximum_point_displacement_m"])
    if not isinstance(window, int) or window < 2 or not 0 < maximum_displacement <= 0.02:
        raise ValueError("Invalid cavity stability requirements")
    inside = np.asarray(primary_inside, bool).copy()
    if (
        points_world.ndim != 2
        or points_world.shape[1] != 3
        or not len(points_world)
        or inside.shape != (len(points_world),)
        or not np.isfinite(points_world).all()
        or not np.isfinite(tolerance_m)
        or tolerance_m < 0
    ):
        raise ValueError("Invalid cavity geometry or tolerance")
    region_counts = []
    for name in profile["mesh_geoms"]:
        geom = model.geom(name).id
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError(f"Cavity envelope must be an explicit mesh: {name}")
        mid = int(model.geom_dataid[geom])
        start, count = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        hull = ConvexHull(model.mesh_vert[start : start + count].astype(float))
        local = (points_world - data.geom_xpos[geom]) @ data.geom_xmat[geom].reshape(3, 3)
        accepted = np.all(
            local @ hull.equations[:, :3].T + hull.equations[:, 3] <= tolerance_m, axis=1
        )
        inside |= accepted
        region_counts.append({"mesh_geom": name, "points_inside": int(accepted.sum())})
    state = released_supported_stability(
        model=model,
        data=data,
        replay_qpos=replay_qpos,
        points_world=points_world,
        object_id=object_id,
        support_bodies=profile["support_bodies"],
        window=window,
        maximum_displacement=maximum_displacement,
    )
    passed = bool(inside.all() and state["released_and_supported"] and state["stable"])
    return {
        "schema": profile["schema"],
        "passed": passed,
        "geometry_passed": bool(inside.all()),
        "outside_point_count": int((~inside).sum()),
        "additional_regions": region_counts,
        **state,
        "tolerance_m": tolerance_m,
    }


def released_supported_stability(
    *,
    model,
    data,
    replay_qpos,
    points_world,
    object_id,
    support_bodies,
    window,
    maximum_displacement,
):
    """Shared read-only contact/release/stability gate, without a region policy."""
    support_ids = set().union(
        *(_rigid_body_group(model, model.body(name).id) for name in support_bodies)
    )
    object_ids = _rigid_body_group(model, object_id)
    support_contacts, other_contacts = [], []
    for contact in data.contact:
        bodies = model.geom_bodyid[contact.geom]
        owned = [int(body) in object_ids for body in bodies]
        if owned[0] == owned[1]:
            continue
        other = int(bodies[1] if owned[0] else bodies[0])
        names = [model.geom(int(g)).name for g in contact.geom]
        (support_contacts if other in support_ids else other_contacts).append(names)
    # Observe the same body-fixed material points in an independent kinematic
    # data copy. Includes rotation; neither replay nor formal physics is stepped.
    rotation = data.xmat[object_id].reshape(3, 3)
    local_points = (points_world - data.xpos[object_id]) @ rotation
    probe = mujoco.MjData(model)
    maximum = 0.0
    for row in replay_qpos[-window::5]:
        probe.qpos[:] = row
        mujoco.mj_forward(model, probe)
        moved = local_points @ probe.xmat[object_id].reshape(3, 3).T + probe.xpos[object_id]
        maximum = max(maximum, float(np.max(np.linalg.norm(moved - points_world, axis=1))))
    stable = len(replay_qpos) >= window and maximum <= maximum_displacement
    return {
        "support_contacts": support_contacts,
        "non_container_contacts": other_contacts,
        "released_and_supported": bool(support_contacts and not other_contacts),
        "stable": stable,
        "observed_window_frames": min(len(replay_qpos), window),
        "maximum_point_displacement_m": maximum,
        "allowed_point_displacement_m": maximum_displacement,
    }
