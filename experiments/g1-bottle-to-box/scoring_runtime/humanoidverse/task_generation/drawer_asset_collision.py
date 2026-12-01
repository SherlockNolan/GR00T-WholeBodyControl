"""Source-mesh-derived thin convex shells for the native tip-out basket.

This is an offline asset repair, not a controller/contact-filter adaptation.
Small spatial tiles avoid the solid convex hull that would fill a concave bin.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError

LEGACY_BASKET_GEOMS = (
    "task10_trash_drawer_bottom_collision",
    "task10_trash_drawer_left_wall_collision",
    "task10_trash_drawer_right_wall_collision",
    "task10_trash_drawer_outer_lip_collision",
    "task10_trash_drawer_inner_lip_collision",
)
PREFIX = "task10_drawer_basket_shell_"


def _clip(polygon, axis, boundary, sign):
    result = []
    previous = polygon[-1]
    pd = sign * (previous[axis] - boundary)
    for point in polygon:
        distance = sign * (point[axis] - boundary)
        if (pd >= 0) != (distance >= 0):
            result.append(previous + pd / (pd - distance) * (point - previous))
        if distance >= 0:
            result.append(point)
        previous, pd = point, distance
    return result


@lru_cache(maxsize=4)
def _shell_tiles(source_text):
    vertices, faces = [], []
    for line in source_text.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices.append([float(v) for v in fields[1:4]])
        elif fields[0] == "f":
            indices = [int(v.split("/")[0]) for v in fields[1:]]
            indices = [v - 1 if v > 0 else len(vertices) + v for v in indices]
            faces.extend(
                (indices[0], indices[i], indices[i + 1]) for i in range(1, len(indices) - 1)
            )
    vertices = np.asarray(vertices)
    triangles = vertices[np.asarray(faces)]
    lower, upper = vertices.min(0), vertices.max(0)
    if not (
        np.isfinite(vertices).all()
        and 0.27 < upper[0] - lower[0] < 0.30
        and 0.15 < upper[2] - lower[2] < 0.18
    ):
        raise ValueError(
            "Unexpected native basket mesh geometry; re-author collision decomposition"
        )
    # Narrow side bands preserve the side walls without filling the interior.
    # 10 mm longitudinal bands resolve the curved thin floor and end lips.
    x_edges = [lower[0], -0.128, 0.128, upper[0]]
    z_edges = np.linspace(lower[2], upper[2], 18)
    tri_lo, tri_hi = triangles.min(1), triangles.max(1)
    pieces = []
    for x in range(3):
        for z in range(len(z_edges) - 1):
            lo = np.array([x_edges[x], lower[1], z_edges[z]])
            hi = np.array([x_edges[x + 1], upper[1], z_edges[z + 1]])
            candidates = triangles[
                np.all(tri_hi >= lo - 1e-10, axis=1) & np.all(tri_lo <= hi + 1e-10, axis=1)
            ]
            points = []
            for triangle in candidates:
                polygon = list(triangle)
                for axis, bound, sign in (
                    (0, lo[0], 1),
                    (0, hi[0], -1),
                    (2, lo[2], 1),
                    (2, hi[2], -1),
                ):
                    if not polygon:
                        break
                    polygon = _clip(polygon, axis, bound, sign)
                points.extend(polygon)
            if len(points) < 4:
                continue
            points = np.unique(np.round(points, 9), axis=0)
            try:
                hull = ConvexHull(points)
            except QhullError:
                continue  # A zero-volume boundary slice adds no physical shell.
            if hull.volume < 1e-12:
                continue
            pieces.append((f"{x:02d}_{z:02d}", points[hull.vertices]))
    if len(pieces) < 40:
        raise ValueError("Incomplete native basket shell decomposition")
    return pieces


def repair_drawer_basket_collision(root: ET.Element) -> dict:
    """Replace legacy solid proxies, preserving visual/binding/inertial frames."""
    import mujoco

    body = next(b for b in root.iter("body") if b.get("name") == "task10_trash_drawer")
    visual = next(g for g in body.findall("geom") if g.get("name", "").endswith("lid_00_visual"))
    asset = root.find("asset")
    source_mesh = next(m for m in asset.findall("mesh") if m.get("name") == visual.get("mesh"))
    source = Path(source_mesh.get("file"))
    if (
        not source.is_absolute()
        or source_mesh.get("scale")
        or any(visual.get(k) for k in ("pos", "quat", "euler"))
    ):
        raise ValueError("Basket repair requires the native untransformed source mesh")
    source_text = source.read_text()
    pieces = _shell_tiles(source_text)

    # Contact geometry must not silently retune the passive hinge dynamics.
    # Freeze the exact existing composite inertia before replacing massful boxes.
    if body.find("inertial") is None:
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        bid = model.body("task10_trash_drawer").id
        ET.SubElement(
            body,
            "inertial",
            {
                "mass": format(float(model.body_mass[bid]), ".17g"),
                "pos": " ".join(format(v, ".17g") for v in model.body_ipos[bid]),
                "quat": " ".join(format(v, ".17g") for v in model.body_iquat[bid]),
                "diaginertia": " ".join(format(v, ".17g") for v in model.body_inertia[bid]),
            },
        )
    for geom in list(body.findall("geom")):
        if geom.get("name") in LEGACY_BASKET_GEOMS or geom.get("name", "").startswith(PREFIX):
            body.remove(geom)
    for mesh in list(asset.findall("mesh")):
        if mesh.get("name", "").startswith(PREFIX):
            asset.remove(mesh)
    for label, points in pieces:
        name = PREFIX + label
        ET.SubElement(
            asset, "mesh", name=name, vertex=" ".join(format(v, ".9g") for v in points.reshape(-1))
        )
        ET.SubElement(
            body,
            "geom",
            name=name + "_collision",
            type="mesh",
            mesh=name,
            mass="0",
            group="3",
            contype="32",
            conaffinity="19",
            condim="4",
            friction="1.1 0.04 0.01",
            solref="0.004 1",
            solimp="0.95 0.99 0.001",
            rgba="0 0 0 0",
        )
    return {
        "schema": "native_tip_out_basket_collision_v1",
        "source_mesh": str(source),
        "source_sha256": hashlib.sha256(source_text.encode()).hexdigest(),
        "convex_shell_pieces": len(pieces),
        "maximum_longitudinal_tile_m": 0.01,
        "legacy_flat_proxies_removed": list(LEGACY_BASKET_GEOMS),
        "inertia_preserved": True,
        "visual_and_binding_frames_changed": False,
        "hinge_and_contact_parameters_changed": False,
    }
