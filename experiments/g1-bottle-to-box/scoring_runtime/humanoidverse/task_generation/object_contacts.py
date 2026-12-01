"""Collision coverage for movable bottles in composed scenes.

World geometry uses bit 2; robot geometry uses bit 1. A movable bottle must
accept both, including newly cloned containers that have no explicit pair.
Visual-only geoms stay disabled, and existing contact pairs retain their solver
parameters. This configures a scene before simulation, never a live state.
"""


def enable_bottle_world_contacts(xml, objects):
    body_names = {
        obj.get("body_name")
        for obj in objects.values()
        if obj.get("category") == "bottle" and obj.get("body_name")
    }
    changed = []
    for body in xml.iter("body"):
        if body.get("name") not in body_names:
            continue
        free = body.find("freejoint") is not None or any(
            j.get("type") == "free" for j in body.findall("joint")
        )
        if not free:
            continue
        for geom in body.iter("geom"):
            contype = int(geom.get("contype", "1"))
            affinity = int(geom.get("conaffinity", "1"))
            if not (contype or affinity):
                continue
            if not affinity & 2:
                geom.set("conaffinity", str(affinity | 2))
                changed.append(geom.get("name"))
    return changed
