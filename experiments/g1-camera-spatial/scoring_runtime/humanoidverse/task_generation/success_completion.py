"""Physical completion checks layered over authored geometric goal predicates."""

import mujoco
import numpy as np

from .containment_regions import _rigid_body_group


def _descendants(model, root):
    result = {root}
    for body in range(root + 1, model.nbody):
        if int(model.body_parentid[body]) in result:
            result.add(body)
    return result


def _contacts(model, data, object_id, support_ids):
    owned = _rigid_body_group(model, object_id)
    hands = {}
    for side in ("left", "right"):
        root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, side + "_wrist_yaw_link")
        hands[side] = _descendants(model, root) if root >= 0 else set()
    held = dict.fromkeys(hands, False)
    support, foreign, pairs = False, False, []
    for contact in data.contact:
        bodies = [int(model.geom_bodyid[g]) for g in contact.geom]
        if (bodies[0] in owned) == (bodies[1] in owned):
            continue
        other = bodies[1] if bodies[0] in owned else bodies[0]
        is_hand = False
        for side in hands:
            held[side] |= other in hands[side]
            is_hand |= other in hands[side]
        support |= other in support_ids
        foreign |= not is_hand
        pairs.append([model.geom(int(g)).name for g in contact.geom])
    return dict(
        hands=held,
        container_support=bool(support),
        external_support=bool(foreign),
        contact_pairs=pairs,
    )


def verify_completion(*, model, data, qpos, objects, check, geometric_result):
    """No stepping, pose changes or task-stage labels; use actual contact states."""
    from .physical_success import _body_name

    obj = model.body(_body_name(objects[str(check["object"])])).id
    kind = check["type"]
    probe = mujoco.MjData(model)
    if kind == "stable_grasp":
        probe.qpos[:] = qpos[0]
        mujoco.mj_forward(model, probe)
        initial_z = float(probe.xpos[obj, 2])
        rows, lifts = [], []
        for q in qpos[-25:]:
            probe.qpos[:] = q
            mujoco.mj_forward(model, probe)
            rows.append(_contacts(model, probe, obj, set()))
            lifts.append(float(probe.xpos[obj, 2] - initial_z))
        hand = str(check["hand"])
        fraction = float(np.mean([r["hands"][hand] for r in rows]))
        external = float(np.mean([r["external_support"] for r in rows]))
        passed = bool(len(rows) == 25 and fraction >= 0.8 and external == 0 and min(lifts) >= 0.08)
        return dict(
            passed=passed,
            sample_frames=len(rows),
            hand_contact_fraction=fraction,
            required_contact_fraction=0.8,
            external_support_fraction=external,
            minimum_lift_from_initial_m=min(lifts),
            required_lift_m=0.08,
            final_contacts=rows[-1]["contact_pairs"],
        )
    if kind != "full_object_containment":
        return dict(passed=True, applicable=False)
    container_name = geometric_result.get("containment_body")
    body_source = "containment_geometry"
    if not container_name:
        # A world-aligned authored goal region has no local-frame body. The
        # semantic container still explicitly identifies its physical asset;
        # use that identity for contact ownership, not the virtual goal region.
        record = objects.get(str(check["container"]), {})
        container_name = record.get("body_name") or record.get("mjcf_body_name")
        body_source = "semantic_container_metadata"
    if not container_name:
        return dict(passed=False, reason="physical_container_body_required")
    container_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(container_name))
    if container_id <= 0:
        return dict(
            passed=False,
            reason="physical_container_body_unavailable",
            container_body=container_name,
        )
    support_ids = _rigid_body_group(model, container_id)
    container = objects[str(check["container"])].get("containment", {})
    union = container.get("supported_cavity_union")
    if union:
        support_ids = set().union(
            *(_rigid_body_group(model, model.body(n).id) for n in union["support_bodies"])
        )
    final = _contacts(model, data, obj, support_ids)
    passed = bool(final["container_support"] and not any(final["hands"].values()))
    result = dict(
        passed=passed,
        released=not any(final["hands"].values()),
        container_support=final["container_support"],
        final_contacts=final["contact_pairs"],
        container_body=container_name,
        container_body_source=body_source,
    )
    # The legacy upper-drawer contract omitted its closing predicate. Verify
    # displacement in metres; the other drawer is a hinge with its own profile.
    if geometric_result.get("interior_geometry_audit"):
        name = "real_deploy_drawer_upper_drawer_slide"
        joint = model.joint(name)
        values = qpos[:, int(joint.qposadr[0])]
        threshold = float(container.get("maximum_closed_displacement_m", 0.01))
        opened = float(values.max()) > threshold
        closed = abs(float(values[-1])) <= threshold
        result["drawer_slide"] = dict(
            joint=name,
            maximum_m=float(values.max()),
            final_m=float(values[-1]),
            closed_tolerance_m=threshold,
            opened=opened,
            closed=closed,
        )
        result["passed"] &= bool(opened and closed)
        # stable_hold_s declares a duration of maintaining the physical goal,
        # not an arbitrary world-position freeze while the drawer is moving.
        count = int(round(float(check.get("stable_hold_s", 0)) / 0.02)) + 1
        from .physical_success import _full_object_containment

        flags = []
        for row in qpos[-count:]:
            probe.qpos[:] = row
            mujoco.mj_forward(model, probe)
            c = _contacts(model, probe, obj, support_ids)
            geometry = _full_object_containment(
                model=model,
                data=probe,
                replay_qpos=qpos,
                objects=objects,
                metadata={},
                object_name=str(check["object"]),
                container_name=str(check["container"]),
                tolerance_m=float(check.get("tolerance_m", 0.01)),
            )
            flags.append(
                bool(
                    c["container_support"]
                    and not any(c["hands"].values())
                    and geometry["containment_passed"]
                )
            )
        hold = bool(len(flags) == count and all(flags))
        result["stable_goal_hold"] = dict(
            passed=hold,
            required_frames=count,
            observed_frames=len(flags),
            passing_frames=sum(flags),
        )
        result["passed"] &= hold
    return result
