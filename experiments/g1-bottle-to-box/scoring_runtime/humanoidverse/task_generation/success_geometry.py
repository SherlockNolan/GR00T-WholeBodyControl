"""Read-only material geometry for physical success checks.

Primitive support points are exact for the six planes of a convex box. For a
nonconvex cavity union we retain covering boxes instead: six extrema alone do
not prove that a curved surface lies inside a union of regions.
"""

import itertools

import mujoco
import numpy as np

from .containment_regions import _rigid_body_group


def box_corners(size):
    return np.asarray(list(itertools.product(*zip(-size, size, strict=True))))


def material_points(model, data, object_id, axes_world, *, cavity_union=False):
    bodies = _rigid_body_group(model, object_id)
    geoms = [
        g
        for g in range(model.ngeom)
        if int(model.geom_bodyid[g]) in bodies
        and (model.geom_rgba[g, 3] > 0 or (model.geom_contype[g] and model.geom_conaffinity[g]))
    ]
    points, kinds = [], set()
    for g in geoms:
        kind = int(model.geom_type[g])
        kinds.add(kind)
        size = np.asarray(model.geom_size[g], float)
        rotation = data.geom_xmat[g].reshape(3, 3)
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(model.geom_dataid[g])
            start, count = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            local = model.mesh_vert[start : start + count]
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            local = box_corners(size)
        elif kind in (
            mujoco.mjtGeom.mjGEOM_SPHERE,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        ):
            if cavity_union:
                extent = size.copy()
                if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                    extent[:] = size[0]
                if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    extent[:] = [size[0], size[0], size[1]]
                if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    extent[:] = [size[0], size[0], size[0] + size[1]]
                local = box_corners(extent)
            else:
                directions = np.concatenate([axes_world.T, -axes_world.T]) @ rotation
                if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                    local = (
                        directions * size**2 / np.linalg.norm(directions * size, axis=1)[:, None]
                    )
                elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    local = np.zeros((6, 3))
                    norms = np.linalg.norm(directions[:, :2], axis=1)
                    np.divide(
                        directions[:, :2] * size[0],
                        norms[:, None],
                        out=local[:, :2],
                        where=norms[:, None] > 1e-15,
                    )
                    local[:, 2] = np.sign(directions[:, 2]) * size[1]
                else:
                    local = directions * size[0]
                    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                        local[:, 2] += np.sign(directions[:, 2]) * size[1]
        else:
            return None, "conservative_local_bounds_corners"
        points.append(local @ rotation.T + data.geom_xpos[g])
    if not points:
        return None, "conservative_local_bounds_corners"
    if kinds == {mujoco.mjtGeom.mjGEOM_MESH}:
        source = "actual_mujoco_visible_mesh_vertices"
    elif kinds <= {mujoco.mjtGeom.mjGEOM_MESH, mujoco.mjtGeom.mjGEOM_BOX}:
        source = "actual_mujoco_mesh_and_box_component_vertices"
    else:
        source = (
            "mujoco_components_with_conservative_primitive_covers"
            if cavity_union
            else "actual_mujoco_mesh_vertices_and_analytic_primitive_extrema"
        )
    return np.concatenate(points), source


def real_deploy_drawer_interior(model, data, container_id):
    """The named drawer's actual inner wall faces, never an enlarged tolerance."""
    rotation = data.xmat[container_id].reshape(3, 3)
    bounds = [[], []]
    # Last entry is the wall's top, so z upper is handled separately.
    faces = [
        ("left_wall", 0, 1),
        ("front_inner_wall", 1, 1),
        ("bottom", 2, 1),
        ("right_wall", 0, -1),
        ("rear_panel", 1, -1),
    ]
    evidence = []
    for suffix, axis, sign in faces:
        name = f"real_deploy_drawer_upper_{suffix}_collision"
        geom = model.geom(name).id
        if (
            model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX
            or int(model.geom_bodyid[geom]) != container_id
        ):
            raise ValueError(f"Unexpected drawer wall geometry: {name}")
        local_rotation = rotation.T @ data.geom_xmat[geom].reshape(3, 3)
        if not np.allclose(local_rotation, np.eye(3), atol=1e-6):
            raise ValueError(f"Drawer wall is not axis aligned: {name}")
        center = (data.geom_xpos[geom] - data.xpos[container_id]) @ rotation
        value = float(center[axis] + sign * model.geom_size[geom, axis])
        bounds[0 if sign > 0 else 1].append(value)
        evidence.append(dict(geom=name, axis=axis, inner_face_m=value))
        if suffix == "left_wall":
            top = float(center[2] + model.geom_size[geom, 2])
    bounds[1].append(top)
    low, high = map(np.asarray, bounds)
    if np.any(low >= high):
        raise ValueError("Invalid drawer collision interior")
    return low, high, evidence
