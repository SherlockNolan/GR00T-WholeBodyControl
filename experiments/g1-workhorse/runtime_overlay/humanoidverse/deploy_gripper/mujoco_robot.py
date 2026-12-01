"""MuJoCo physical robot runtime and motion-tracking integration."""

from humanoidverse.deploy_gripper.mujoco_common import *  # noqa: F401,F403
from humanoidverse.utils.g1_ankle_hardware import (
    configure_native_ankle_actuators,
    uses_configured_native_ankle_caps,
)

from humanoidverse.deploy_gripper.mujoco_viewer import MViewerPlugin


class MujocoRobot(URCIRobot, MViewerPlugin):
    REAL = False

    HANG = False

    RAND_NOISE: bool = False
    RAND_DELAY: bool = False
    RAND_MASK: bool = False
    RAND_IMU: bool = False
    RAND_RADIAL: bool = False
    RAND_OFFSET: bool = False
    TANH_ATTACK: bool = False

    noise_imu_type: str = "ou"  # 'white' or 'ou' or 'pink'
    noise_imu_rpy: float = 3  # degree
    noise_imu_omega: float = 0.2  # rad/s
    # noise_imu_omega:float = 0.3     # rad/s
    noise_imu_ou_theta: float = 1  # 1/s
    # noise_imu_ou_theta:float = 0.3    # 1/s

    noise_ratio = 3e-2
    # delay_ratio = (4, 25) # unit: ms
    delay_ratio = (4, 20)  # unit: ms
    mask_ratio = 0.7
    mk_rand_noise = lambda tens, ratio: (
        (tens * (1 + torch.randn_like(tens) * ratio))
        if isinstance(tens, torch.Tensor)
        else (tens * (1 + np.random.randn(*tens.shape).astype(tens.dtype) * ratio))
    )  # type: ignore
    # mk_rand_noise = lambda tens, ratio: tens * (1 + np.random.randn(*tens.shape).astype(tens.dtype) * ratio) # type: ignore

    # print_torque = lambda tau: print(f"tau (norm, max) = {torch.norm(tau):.2f}, \t{torch.max(tau):.2f}", end='\r')
    print_torque = lambda tau: print(
        f"tau (norm, max) = {np.linalg.norm(tau):.2f}, \t{np.max(tau):.2f}", end="\r"
    )

    def _make_control_joint_mappings(self):
        self.control_joint_ids = []
        self.control_qpos_indices = []
        self.control_qvel_indices = []

        for dof_name in self.dof_names:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, dof_name)
            if joint_id < 0:
                raise ValueError(f"Joint '{dof_name}' not found in MuJoCo model")

            joint_type = self.model.jnt_type[joint_id]
            if joint_type not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                raise ValueError(f"Joint '{dof_name}' is not a 1-DoF controllable joint")

            self.control_joint_ids.append(joint_id)
            self.control_qpos_indices.append(self.model.jnt_qposadr[joint_id])
            self.control_qvel_indices.append(self.model.jnt_dofadr[joint_id])

        self.control_joint_ids = np.array(self.control_joint_ids, dtype=np.int32)
        self.control_qpos_indices = np.array(self.control_qpos_indices, dtype=np.int32)
        self.control_qvel_indices = np.array(self.control_qvel_indices, dtype=np.int32)

        self.actuator_joint_names = []
        self.actuator_name_to_id = {}
        for actuator_id in range(self.model.nu):
            joint_id = int(self.model.actuator_trnid[actuator_id, 0])
            if joint_id < 0:
                raise ValueError(f"Actuator {actuator_id} is not bound to a joint")
            joint_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            resolved_name = joint_name if joint_name else f"joint_{joint_id}"
            self.actuator_joint_names.append(resolved_name)
            self.actuator_name_to_id[resolved_name] = actuator_id

        try:
            self.policy_actuator_ids = np.array(
                [self.actuator_name_to_id[name] for name in self.dof_names],
                dtype=np.int32,
            )
        except KeyError as exc:
            raise ValueError(
                f"Policy joint actuator '{exc.args[0]}' is missing from MuJoCo model actuators"
            ) from exc

        self.ctrl_to_dof_indices = np.arange(len(self.dof_names), dtype=np.int32)

        self.extra_control_joint_ids = np.zeros(0, dtype=np.int32)
        self.extra_control_qpos_indices = np.zeros(0, dtype=np.int32)
        self.extra_control_qvel_indices = np.zeros(0, dtype=np.int32)
        self.extra_control_actuator_ids = np.zeros(0, dtype=np.int32)
        if getattr(self, "extra_control_enabled", False):
            self.extra_control_joint_ids = np.array(
                [
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                    for name in self.extra_control_dof_names
                ],
                dtype=np.int32,
            )
            if np.any(self.extra_control_joint_ids < 0):
                missing = [
                    name
                    for name, joint_id in zip(
                        self.extra_control_dof_names, self.extra_control_joint_ids.tolist()
                    )
                    if joint_id < 0
                ]
                raise ValueError(f"Extra control joints not found in MuJoCo model: {missing}")
            self.extra_control_qpos_indices = np.array(
                [self.model.jnt_qposadr[joint_id] for joint_id in self.extra_control_joint_ids],
                dtype=np.int32,
            )
            self.extra_control_qvel_indices = np.array(
                [self.model.jnt_dofadr[joint_id] for joint_id in self.extra_control_joint_ids],
                dtype=np.int32,
            )
            try:
                self.extra_control_actuator_ids = np.array(
                    [self.actuator_name_to_id[name] for name in self.extra_control_dof_names],
                    dtype=np.int32,
                )
            except KeyError as exc:
                raise ValueError(
                    f"Extra control actuator for joint '{exc.args[0]}' is missing from MuJoCo model actuators"
                ) from exc

        if [self.actuator_joint_names[idx] for idx in self.policy_actuator_ids.tolist()] != list(
            self.dof_names
        ):
            logger.warning(
                "MuJoCo actuator order differs from cfg.robot.dof_names; applying control remapping."
            )

        self.policy_ctrl_range = (
            self.model.actuator_ctrlrange[self.policy_actuator_ids].astype(np.float64).copy()
        )
        self.policy_actuator_is_position = np.array(
            [
                (
                    int(self.model.actuator_biastype[actuator_id])
                    == int(mujoco.mjtBias.mjBIAS_AFFINE)
                    and abs(
                        float(self.model.actuator_gainprm[actuator_id, 0])
                        + float(self.model.actuator_biasprm[actuator_id, 1])
                    )
                    < 1e-6
                )
                for actuator_id in self.policy_actuator_ids.tolist()
            ],
            dtype=bool,
        )
        if np.all(self.policy_actuator_is_position):
            self.policy_actuator_mode = "position"
        elif not np.any(self.policy_actuator_is_position):
            self.policy_actuator_mode = "torque"
        else:
            mixed_ids = np.nonzero(self.policy_actuator_is_position)[0].tolist()
            raise ValueError(
                f"Mixed actuator control modes detected in policy joints; position-actuator indices: {mixed_ids}"
            )

        configured_native_caps = uses_configured_native_ankle_caps(
            getattr(getattr(self, "cfg", None), "robot", None)
        )
        self.hardware_ankle_limits_enabled = configured_native_caps or os.environ.get(
            "G1_HARDWARE_ANKLE_LIMITS_ENABLED", "false"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self.native_ankle_actuator_indices = np.zeros(0, dtype=np.int32)
        if self.hardware_ankle_limits_enabled:
            self.native_ankle_actuator_indices = configure_native_ankle_actuators(
                self.model, self.dof_names, self.policy_actuator_ids
            )
            logger.info(
                "G1 native ankle force caps enabled: roll/pitch 35/40 Nm; "
                "native control limits preserved; no extra ankle software clamps"
            )

    def _limit_policy_motor_torques(self, tau):
        # Ankles rely only on native forcerange. Preserve legacy motor speed /
        # torque envelopes for every other joint, including wrists and hands.
        indices = getattr(self, "native_ankle_actuator_indices", np.zeros(0, dtype=np.int32))
        native_tau = tau[indices].copy()
        limited = clip_torques_to_actuator_limits(
            tau,
            self.dq,
            self.actuator_max_torque,
            self.actuator_max_torque_speed,
            self.actuator_no_load_speed,
        )
        limited[indices] = native_tau
        return limited

    def verify_dof_order(self):
        """验证并打印DOF顺序信息"""
        print("=== DOF Order Verification ===")
        print(f"data.qpos shape: {self.data.qpos.shape}")
        print(f"controlled qpos shape: {self.control_qpos_indices.shape}")
        print(f"Expected DOF count: {self.num_dofs}")

        # 打印当前关节角度值和对应的关节名称
        print("\n当前关节状态:")
        for i, qpos_idx in enumerate(self.control_qpos_indices):
            joint_name = self.dof_names[i]
            angle_deg = np.degrees(self.data.qpos[qpos_idx])
            print(
                f"  DOF[{i:2d}]: {joint_name:20s} = {self.data.qpos[qpos_idx]:8.4f} rad ({angle_deg:7.2f}°)"
            )

        # 检查是否有期望的关节名称顺序
        expected_joints = [
            # 你可以在这里列出期望的关节顺序
            # 例如: "left_hip_yaw", "left_hip_roll", "left_hip_pitch", ...
        ]

        if expected_joints:
            print("\n期望顺序验证:")
            for i, expected_name in enumerate(expected_joints):
                if i < len(self.control_qpos_indices):
                    actual_name = self.dof_names[i]

                    match = "✓" if expected_name == actual_name else "✗"
                    print(f"  {match} DOF[{i:2d}]: 期望 '{expected_name}' vs 实际 '{actual_name}'")

        print("===============================\n")

    def log_control_alignment(self, num_joints: int = 6):
        count = min(num_joints, self.num_actions)
        logger.info(
            f"URCI actuator profile source: {getattr(self, 'actuator_profile_source', 'unknown')}"
        )
        for idx in range(count):
            logger.info(
                "Joint[{idx}] {joint}: policy(kp={pkp:.3f}, kd={pkd:.3f}) | "
                "actuator(kp={akp:.3f}, kd={akd:.3f}, max_tau={tau:.3f}, "
                "max_tau_speed={mts:.3f}, no_load_speed={nls:.3f}) | expr={expr}".format(
                    idx=idx,
                    joint=self.dof_names[idx],
                    pkp=self.policy_kp[idx],
                    pkd=self.policy_kd[idx],
                    akp=self.actuator_kp[idx],
                    akd=self.actuator_kd[idx],
                    tau=self.actuator_max_torque[idx],
                    mts=self.actuator_max_torque_speed[idx],
                    nls=self.actuator_no_load_speed[idx],
                    expr=self.actuator_match_exprs[idx],
                )
            )

        ctrl_joint_names = [
            self.actuator_joint_names[idx] for idx in self.policy_actuator_ids.tolist()
        ]
        logger.info(f"MuJoCo policy actuator ids: {self.policy_actuator_ids.tolist()}")
        logger.info(f"MuJoCo actuator joint order: {self.actuator_joint_names}")
        logger.info(f"Policy/DOF joint order: {list(self.dof_names)}")
        logger.info(f"Resolved policy actuator joints: {ctrl_joint_names}")
        logger.info(f"Resolved policy actuator mode: {self.policy_actuator_mode}")
        if getattr(self, "extra_control_enabled", False):
            logger.info(
                f"Extra control actuator ids: {self.extra_control_actuator_ids.tolist()} "
                f"for joints {list(self.extra_control_dof_names)}"
            )

    def _build_ref_motion_visualization_topology(self):
        if self.body_indices is not None:
            base_body_ids = [int(body_id) for body_id in self.body_indices.tolist()]
        else:
            base_body_ids = list(range(1, self.model.nbody))

        body_to_marker = {body_id: marker_idx for marker_idx, body_id in enumerate(base_body_ids)}
        edges: list[tuple[int, int]] = []

        for child_body_id in base_body_ids:
            parent_body_id = int(self.model.body_parentid[child_body_id])
            if parent_body_id in body_to_marker:
                edges.append((body_to_marker[parent_body_id], body_to_marker[child_body_id]))

        extend_parent_ids = getattr(self, "extend_body_parent_ids", np.zeros(0, dtype=np.int32))
        base_marker_count = len(base_body_ids)
        for extend_offset, parent_body_id in enumerate(extend_parent_ids.tolist()):
            parent_body_id = int(parent_body_id)
            if parent_body_id in body_to_marker:
                edges.append((body_to_marker[parent_body_id], base_marker_count + extend_offset))

        self._ref_motion_edges = edges
        self._ref_motion_base_marker_count = base_marker_count

    def _sync_extra_control_targets_after_reset(self):
        if not getattr(self, "extra_control_enabled", False):
            return
        self.data.qpos[self.extra_control_qpos_indices] = self.extra_control_target_q.copy()
        self.data.qvel[self.extra_control_qvel_indices] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _adjust_motion_lib_initial_state_for_reset(self):
        enabled = OmegaConf.select(
            self.cfg,
            "deploy.pick_place_sequence.motion_init_ground_probe.enabled",
            default=True,
        )
        if isinstance(enabled, str):
            enabled = enabled.strip().lower() in {"1", "true", "yes", "on"}
        if not bool(enabled):
            return
        if not all(
            hasattr(self, attr)
            for attr in (
                "model",
                "root_init_pos",
                "root_init_rot",
                "dof_init_pos",
                "control_qpos_indices",
            )
        ):
            return

        target_penetration = max(
            0.0,
            float(
                OmegaConf.select(
                    self.cfg,
                    "deploy.pick_place_sequence.motion_init_ground_probe.target_penetration_m",
                    default=0.0005,
                )
            ),
        )
        max_adjust = max(
            0.0,
            float(
                OmegaConf.select(
                    self.cfg,
                    "deploy.pick_place_sequence.motion_init_ground_probe.max_adjust_m",
                    default=0.12,
                )
            ),
        )
        if max_adjust <= 0.0:
            return

        floor_geom_ids = {
            geom_id
            for geom_name in ("floor", "ground")
            for geom_id in [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)]
            if geom_id >= 0
        }
        if not floor_geom_ids:
            return

        foot_body_names = set(OmegaConf.select(self.cfg, "robot.contact_bodies", default=[]))
        foot_body_names.update(OmegaConf.select(self.cfg, "robot.feet_body_names", default=[]))
        foot_body_ids = {
            body_id
            for body_name in foot_body_names
            for body_id in [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, str(body_name))]
            if body_id >= 0
        }
        if not foot_body_ids:
            return

        probe = mujoco.MjData(self.model)
        probe.qpos[:] = self.model.qpos0.copy()
        probe.qvel[:] = 0.0
        probe.qpos[:3] = self.root_init_pos
        probe.qpos[3:7] = self.root_init_rot[[3, 0, 1, 2]]
        probe.qpos[self.control_qpos_indices] = self.dof_init_pos
        if (
            getattr(self, "extra_control_enabled", False)
            and len(getattr(self, "extra_control_qpos_indices", ())) > 0
        ):
            probe.qpos[self.extra_control_qpos_indices] = self.extra_control_target_q.copy()
            probe.qvel[self.extra_control_qvel_indices] = 0.0
        mujoco.mj_forward(self.model, probe)

        min_foot_floor_dist = None
        nonfoot_ground_contacts: list[tuple[str, str, float]] = []
        for contact_idx in range(probe.ncon):
            contact = probe.contact[contact_idx]
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)
            body1 = int(self.model.geom_bodyid[geom1])
            body2 = int(self.model.geom_bodyid[geom2])
            geom1_is_floor = geom1 in floor_geom_ids
            geom2_is_floor = geom2 in floor_geom_ids
            if not geom1_is_floor and not geom2_is_floor:
                continue
            other_body = body2 if geom1_is_floor else body1
            if other_body in foot_body_ids:
                dist = float(contact.dist)
                min_foot_floor_dist = (
                    dist if min_foot_floor_dist is None else min(min_foot_floor_dist, dist)
                )
            else:
                name1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom1) or str(geom1)
                name2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom2) or str(geom2)
                nonfoot_ground_contacts.append((name1, name2, float(contact.dist)))

        if nonfoot_ground_contacts:
            logger.warning(
                "Motion-lib reset frame has non-foot ground contacts before adjustment: {}",
                [(a, b, round(d, 6)) for a, b, d in nonfoot_ground_contacts[:8]],
            )
        if min_foot_floor_dist is None:
            return

        desired_min_dist = -target_penetration
        if min_foot_floor_dist >= desired_min_dist:
            return

        needed_adjustment = desired_min_dist - min_foot_floor_dist
        adjustment = min(needed_adjustment, max_adjust)
        self.root_init_pos[2] += adjustment
        logger.info(
            "Adjusted motion-lib initial root height by {:.4f}m "
            "(foot/floor min_dist {:.4f}m -> target {:.4f}m, needed {:.4f}m, max {:.4f}m)",
            adjustment,
            min_foot_floor_dist,
            desired_min_dist,
            needed_adjustment,
            max_adjust,
        )
        if adjustment < needed_adjustment - 1e-6:
            logger.warning(
                "Motion-lib reset frame remains below target foot/floor penetration after bounded adjustment: "
                "remaining {:.4f}m. Increase deploy.pick_place_sequence.motion_init_ground_probe.max_adjust_m "
                "if this initial pose still destabilizes MuJoCo.",
                needed_adjustment - adjustment,
            )

    def _initialize_reference_override_scene_cache(self):
        self.reference_override_scene_metadata = None
        self.reference_override_scene_objects = {}
        self.reference_override_scene_body_ids = {}

        scene_metadata_path = OmegaConf.select(
            self.cfg, "deploy.grasp_scene.scene_metadata", default=None
        )
        if not scene_metadata_path:
            return

        metadata_path = Path(scene_metadata_path)
        if not metadata_path.is_absolute():
            metadata_path = Path.cwd() / metadata_path
        if not metadata_path.exists():
            logger.warning(f"Reference override scene metadata not found: {metadata_path}")
            return

        try:
            self.reference_override_scene_metadata = json.loads(metadata_path.read_text())
        except Exception as exc:
            logger.warning(
                f"Failed to load reference override scene metadata {metadata_path}: {exc}"
            )
            return

        objects = self.reference_override_scene_metadata.get("scene_graph", {}).get("objects", [])
        for object_index, scene_object in enumerate(objects):
            object_name = str(scene_object.get("name", f"object_{object_index}")).replace(" ", "_")
            self.reference_override_scene_objects[object_name] = scene_object
            body_name = str(
                scene_object.get("runtime_body_name")
                or scene_object.get("mjcf_body_name")
                or scene_object.get("body_name")
                or f"scene_{object_name}"
            )
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if body_id >= 0:
                self.reference_override_scene_body_ids[object_name] = int(body_id)
            else:
                log_fn = (
                    logger.info
                    if str(scene_object.get("type", "")) == "placement_target"
                    else logger.warning
                )
                log_fn(
                    f"Reference override target body '{body_name}' not found in MuJoCo model; "
                    "falling back to metadata pose when needed."
                )

    def get_site_world_position(self, site_name: str):
        site_name = str(site_name).strip()
        if not site_name:
            return None
        if not hasattr(self, "_site_name_to_id"):
            self._site_name_to_id = {}
        site_id = self._site_name_to_id.get(site_name)
        if site_id is None:
            site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            if site_id < 0:
                logger.warning(
                    f"Gripper state machine site {site_name!r} not found in MuJoCo model"
                )
                self._site_name_to_id[site_name] = -1
                return None
            self._site_name_to_id[site_name] = int(site_id)
        if site_id < 0:
            return None
        return torch.tensor(self.data.site_xpos[int(site_id)].copy(), dtype=torch.float32)

    def get_model_equality_count(self) -> int:
        return int(self.model.neq)

    def get_object_hand_contact_summary(self, object_body_name: str) -> dict[str, object]:
        object_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, str(object_body_name)
        )
        counts: dict[str, object] = {
            "left": 0,
            "right": 0,
            "other": 0,
            "details": {"left": [], "right": [], "other": []},
        }
        if object_body_id < 0:
            return counts
        for contact_index in range(int(self.data.ncon)):
            contact = self.data.contact[contact_index]
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)
            body1 = int(self.model.geom_bodyid[geom1])
            body2 = int(self.model.geom_bodyid[geom2])
            if object_body_id not in {body1, body2}:
                continue
            robot_body_id = body2 if body1 == object_body_id else body1
            robot_body_name = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, robot_body_id) or ""
            )
            if robot_body_name.startswith("left_hand_"):
                side = "left"
            elif robot_body_name.startswith("right_hand_"):
                side = "right"
            else:
                side = "other"
            counts[side] = int(counts[side]) + 1
            contact_force = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(self.model, self.data, contact_index, contact_force)
            robot_geom = geom2 if body1 == object_body_id else geom1
            object_geom = geom1 if body1 == object_body_id else geom2
            detail = {
                "robot_body_name": robot_body_name,
                "robot_geom_name": mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_GEOM, robot_geom
                )
                or "",
                "object_geom_name": mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_GEOM, object_geom
                )
                or "",
                "position": np.asarray(contact.pos, dtype=np.float64).tolist(),
                "distance_m": float(contact.dist),
                "normal_force_n": float(contact_force[0]),
            }
            counts["details"][side].append(detail)
        return counts

    def get_named_joint_positions(self, joint_names: list[str]) -> dict[str, float]:
        positions: dict[str, float] = {}
        for joint_name in joint_names:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, str(joint_name))
            if joint_id < 0:
                continue
            qpos_adr = int(self.model.jnt_qposadr[joint_id])
            positions[str(joint_name)] = float(self.data.qpos[qpos_adr])
        return positions

    def get_object_hand_geometry_proximity(
        self, object_body_name: str, side: str
    ) -> dict[str, object] | None:
        object_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, str(object_body_name)
        )
        if object_body_id < 0:
            return None
        side_prefix = f"{str(side).strip().lower()}_hand_"
        object_geoms = [
            geom_id
            for geom_id in np.flatnonzero(self.model.geom_bodyid == object_body_id)
            if int(self.model.geom_contype[geom_id]) != 0
        ]
        hand_geoms = [
            geom_id
            for geom_id in range(int(self.model.ngeom))
            if (
                int(self.model.geom_contype[geom_id]) != 0
                and mujoco.mj_id2name(
                    self.model,
                    mujoco.mjtObj.mjOBJ_BODY,
                    int(self.model.geom_bodyid[geom_id]),
                )
                or ""
            ).startswith(side_prefix)
        ]
        best: dict[str, object] | None = None
        fromto = np.zeros(6, dtype=np.float64)
        for object_geom in object_geoms:
            for hand_geom in hand_geoms:
                distance = float(
                    mujoco.mj_geomDistance(
                        self.model,
                        self.data,
                        int(object_geom),
                        int(hand_geom),
                        1.0,
                        fromto,
                    )
                )
                if best is None or distance < float(best["distance_m"]):
                    best = {
                        "distance_m": distance,
                        "object_geom": mujoco.mj_id2name(
                            self.model, mujoco.mjtObj.mjOBJ_GEOM, int(object_geom)
                        ),
                        "hand_geom": mujoco.mj_id2name(
                            self.model, mujoco.mjtObj.mjOBJ_GEOM, int(hand_geom)
                        ),
                        "nearest_points_world": fromto.copy().tolist(),
                    }
        return best

    def get_body_world_state(self, body_name: str) -> dict[str, object] | None:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, str(body_name))
        if body_id < 0:
            return None
        linear_velocity = np.zeros(3, dtype=np.float64)
        angular_velocity = np.zeros(3, dtype=np.float64)
        if int(self.model.body_jntnum[body_id]) == 1:
            joint_id = int(self.model.body_jntadr[body_id])
            if int(self.model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE):
                dof_adr = int(self.model.jnt_dofadr[joint_id])
                linear_velocity = np.asarray(
                    self.data.qvel[dof_adr : dof_adr + 3], dtype=np.float64
                ).copy()
                angular_velocity = np.asarray(
                    self.data.qvel[dof_adr + 3 : dof_adr + 6], dtype=np.float64
                ).copy()
        return {
            "position": np.asarray(self.data.xpos[body_id], dtype=np.float64).copy(),
            "quaternion_wxyz": np.asarray(self.data.xquat[body_id], dtype=np.float64).copy(),
            "linear_velocity": linear_velocity,
            "angular_velocity": angular_velocity,
        }

    def solve_pick_place_lift_joint_target(
        self,
        site_name: str,
        lift_height_m: float,
    ) -> dict[str, object] | None:
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, str(site_name))
        if site_id < 0:
            return None
        side = "left" if str(site_name).strip().lower().startswith("left_") else "right"
        controlled_names = {
            f"{side}_shoulder_pitch_joint",
            f"{side}_shoulder_roll_joint",
            f"{side}_shoulder_yaw_joint",
            f"{side}_elbow_joint",
        }
        policy_indices = [
            index for index, name in enumerate(self.dof_names) if str(name) in controlled_names
        ]
        if len(policy_indices) < 3:
            return None

        probe = mujoco.MjData(self.model)
        probe.qpos[:] = self.data.qpos
        probe.qvel[:] = 0.0
        mujoco.mj_forward(self.model, probe)
        start_site = np.asarray(probe.site_xpos[site_id], dtype=np.float64).copy()
        target_site = start_site.copy()
        target_site[2] += max(0.0, float(lift_height_m))
        start_policy_q = np.asarray(probe.qpos[self.control_qpos_indices], dtype=np.float64).copy()
        qpos_indices = np.asarray(self.control_qpos_indices, dtype=np.int64)[policy_indices]
        qvel_indices = np.asarray(self.control_qvel_indices, dtype=np.int64)[policy_indices]

        jac_pos = np.zeros((3, self.model.nv), dtype=np.float64)
        jac_rot = np.zeros((3, self.model.nv), dtype=np.float64)
        residual = float("inf")
        iterations = 0
        for iterations in range(1, 101):
            mujoco.mj_forward(self.model, probe)
            error = target_site - np.asarray(probe.site_xpos[site_id], dtype=np.float64)
            residual = float(np.linalg.norm(error))
            if residual <= 0.0025:
                break
            jac_pos.fill(0.0)
            jac_rot.fill(0.0)
            mujoco.mj_jacSite(self.model, probe, jac_pos, jac_rot, site_id)
            jac = jac_pos[:, qvel_indices]
            damping = 2.5e-4
            delta = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(3), error)
            delta_norm = float(np.linalg.norm(delta))
            if delta_norm > 0.04:
                delta *= 0.04 / delta_norm
            probe.qpos[qpos_indices] += delta
            for policy_index, qpos_index in zip(policy_indices, qpos_indices):
                joint_id = mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    str(self.dof_names[policy_index]),
                )
                lower = max(
                    float(self.model.jnt_range[joint_id, 0]),
                    float(start_policy_q[policy_index] - 0.55),
                )
                upper = min(
                    float(self.model.jnt_range[joint_id, 1]),
                    float(start_policy_q[policy_index] + 0.55),
                )
                probe.qpos[qpos_index] = np.clip(probe.qpos[qpos_index], lower, upper)

        mujoco.mj_forward(self.model, probe)
        achieved_site = np.asarray(probe.site_xpos[site_id], dtype=np.float64).copy()
        target_policy_q = np.asarray(probe.qpos[self.control_qpos_indices], dtype=np.float64).copy()

        # The lift IK intentionally changes only the selected arm.  Do not seed
        # its leg references from the measured state: doing so copies any
        # transient ankle roll at grasp time into both current and future lift
        # references, where it persists as an apparent single-foot stance.  The
        # active motion's terminal lower-body reference is already continuous
        # with the navigation settle, so retain it for the six leg joints on
        # each side while leaving the arm IK and its physical starting state
        # unchanged.
        current_ref = np.asarray(
            getattr(self, "current_ref_joint_pos", ()), dtype=np.float64
        ).reshape(-1)
        if current_ref.shape == start_policy_q.shape:
            support_indices = np.asarray(
                [
                    index
                    for index, name in enumerate(self.dof_names)
                    if any(token in str(name) for token in ("_hip_", "_knee_", "_ankle_"))
                ],
                dtype=np.int64,
            )
            start_policy_q[support_indices] = current_ref[support_indices]
            target_policy_q[support_indices] = current_ref[support_indices]
        return {
            "success": bool(residual <= 0.01),
            "iterations": int(iterations),
            "residual_m": float(np.linalg.norm(target_site - achieved_site)),
            "start_site_world": start_site,
            "target_site_world": target_site,
            "achieved_site_world": achieved_site,
            "start_policy_dof_pos": start_policy_q,
            "target_policy_dof_pos": target_policy_q,
            "controlled_policy_indices": np.asarray(policy_indices, dtype=np.int64),
        }

    def get_reference_override_target(self, entry_cfg, *, future_step: int | None = None):
        if self.reference_override_scene_metadata is None:
            return None

        object_name = str(entry_cfg.get("target_object_name", "")).strip()
        if not object_name:
            return None

        scene_object = self.reference_override_scene_objects.get(object_name)
        if scene_object is None:
            logger.warning(
                f"Reference override object '{object_name}' not present in scene metadata"
            )
            return None

        use_live_object_pose = bool(entry_cfg.get("use_live_object_pose", True))
        pose = scene_object.get("pose", {})
        object_pos = [float(v) for v in pose.get("position", [0.0, 0.0, 0.0])]
        object_quat_wxyz = quat_normalize_wxyz(pose.get("quaternion", [1.0, 0.0, 0.0, 0.0]))

        if use_live_object_pose:
            body_id = self.reference_override_scene_body_ids.get(object_name)
            if (
                body_id is not None
                and hasattr(self, "rigid_body_pos")
                and hasattr(self, "_rigid_body_rot_tensor")
            ):
                object_pos = self.rigid_body_pos[body_id].astype(np.float64).tolist()
                object_quat_xyzw = self._rigid_body_rot_tensor[body_id].detach().cpu().numpy()
                object_quat_wxyz = [
                    float(object_quat_xyzw[3]),
                    float(object_quat_xyzw[0]),
                    float(object_quat_xyzw[1]),
                    float(object_quat_xyzw[2]),
                ]

        reference_profile = "g1" if getattr(self, "_is_g1_hand", False) else "adam"
        gripper_side = str(entry_cfg.get("gripper_side", "right") or "right").strip().lower()
        if gripper_side not in {"left", "right"}:
            raise ValueError(f"Unsupported reference override gripper side {gripper_side!r}")
        grasp_pose = resolve_grasp_pose_default(
            scene_object,
            object_pos,
            object_quat_wxyz,
            hand=gripper_side,
            reference_profile=reference_profile,
        )
        if grasp_pose is None:
            logger.warning(
                f"Reference override object '{object_name}' has no grasp_pose in scene metadata"
            )
            return None

        grasp_center_pos = grasp_pose["world_grasp_position"]
        pregrasp_center_pos = grasp_pose["world_pregrasp_position"]
        authored_grasp_quat_wxyz = grasp_pose["world_quaternion_wxyz"]
        grasp_center_quat_wxyz = grasp_pose.get("world_gripper_center_quaternion_wxyz")
        grasp_ee_quat_wxyz = grasp_pose.get("world_gripper_ee_quaternion_wxyz")
        if grasp_center_quat_wxyz is not None:
            grasp_ee_pos = gripper_center_pose_to_gripper_ee_pose_wxyz(
                grasp_center_pos,
                grasp_center_quat_wxyz,
                hand=gripper_side,
                reference_profile=reference_profile,
            )
            grasp_tracking_pos = gripper_center_pose_to_tracking_pose_wxyz(
                grasp_center_pos,
                grasp_center_quat_wxyz,
                hand=gripper_side,
                reference_profile=reference_profile,
            )
            grasp_wrist_pos = gripper_center_pose_to_wrist_pose_wxyz(
                grasp_center_pos,
                grasp_center_quat_wxyz,
                hand=gripper_side,
                reference_profile=reference_profile,
            )
            pregrasp_ee_pos = (
                gripper_center_pose_to_gripper_ee_pose_wxyz(
                    pregrasp_center_pos,
                    grasp_center_quat_wxyz,
                    hand=gripper_side,
                    reference_profile=reference_profile,
                )
                if pregrasp_center_pos is not None
                else None
            )
            pregrasp_tracking_pos = (
                gripper_center_pose_to_tracking_pose_wxyz(
                    pregrasp_center_pos,
                    grasp_center_quat_wxyz,
                    hand=gripper_side,
                    reference_profile=reference_profile,
                )
                if pregrasp_center_pos is not None
                else None
            )
            pregrasp_wrist_pos = (
                gripper_center_pose_to_wrist_pose_wxyz(
                    pregrasp_center_pos,
                    grasp_center_quat_wxyz,
                    hand=gripper_side,
                    reference_profile=reference_profile,
                )
                if pregrasp_center_pos is not None
                else None
            )
            if grasp_ee_quat_wxyz is None or reference_profile == "g1":
                grasp_ee_quat_wxyz = gripper_center_quaternion_to_gripper_ee_quaternion_wxyz(
                    grasp_center_quat_wxyz,
                    hand=gripper_side,
                    reference_profile=reference_profile,
                )
            grasp_wrist_quat_wxyz = gripper_center_quaternion_to_wrist_quaternion_wxyz(
                grasp_center_quat_wxyz,
                hand=gripper_side,
                reference_profile=reference_profile,
            )
        else:
            grasp_ee_pos = grasp_center_pos
            grasp_tracking_pos = grasp_center_pos
            grasp_wrist_pos = grasp_center_pos
            pregrasp_ee_pos = pregrasp_center_pos
            pregrasp_tracking_pos = pregrasp_center_pos
            pregrasp_wrist_pos = pregrasp_center_pos
            if grasp_ee_quat_wxyz is None:
                grasp_ee_quat_wxyz = authored_grasp_quat_wxyz
            grasp_wrist_quat_wxyz = grasp_ee_quat_wxyz

        return {
            "object_name": object_name,
            "gripper_side": gripper_side,
            "object_world_position": object_pos,
            "object_world_quaternion_wxyz": object_quat_wxyz,
            "grasp_world_position": grasp_center_pos,
            "pregrasp_world_position": pregrasp_center_pos,
            "approach_world_position": pregrasp_center_pos,
            "grasp_center_world_position": grasp_center_pos,
            "pregrasp_center_world_position": pregrasp_center_pos,
            "approach_center_world_position": pregrasp_center_pos,
            "grasp_ee_world_position": grasp_ee_pos,
            "pregrasp_ee_world_position": pregrasp_ee_pos,
            "approach_ee_world_position": pregrasp_ee_pos,
            "grasp_tracking_world_position": grasp_tracking_pos,
            "grasp_wrist_world_position": grasp_wrist_pos,
            "pregrasp_tracking_world_position": pregrasp_tracking_pos,
            "pregrasp_wrist_world_position": pregrasp_wrist_pos,
            "approach_tracking_world_position": pregrasp_tracking_pos,
            "approach_wrist_world_position": pregrasp_wrist_pos,
            "authored_grasp_world_quaternion_wxyz": authored_grasp_quat_wxyz,
            "grasp_center_world_quaternion_wxyz": grasp_center_quat_wxyz,
            "grasp_ee_world_quaternion_wxyz": grasp_ee_quat_wxyz,
            "grasp_wrist_world_quaternion_wxyz": grasp_wrist_quat_wxyz,
            "pregrasp_wrist_world_quaternion_wxyz": grasp_wrist_quat_wxyz,
            "approach_wrist_world_quaternion_wxyz": grasp_wrist_quat_wxyz,
            "grasp_world_quaternion_wxyz": grasp_ee_quat_wxyz,
            "g1_gripper_center_palm_offset_m": grasp_pose.get("g1_gripper_center_palm_offset_m"),
            "g1_gripper_center_palm_axis_world": grasp_pose.get(
                "g1_gripper_center_palm_axis_world"
            ),
            # Preserve task-specific placement semantics (notably Task 10's
            # bin bounds) in the resolved runtime target used after release.
            "containment": (
                copy.deepcopy(scene_object.get("containment"))
                if isinstance(scene_object.get("containment"), dict)
                else None
            ),
            "local_bounds": (
                copy.deepcopy(scene_object.get("local_bounds"))
                if isinstance(scene_object.get("local_bounds"), dict)
                else None
            ),
            "future_step": future_step,
        }

    def __init__(self, cfg):
        super().__init__(cfg)
        self._web_ui = None
        self._initialize_phase_overlay()

        def signal_handler(sig, frame):
            logger.info("Ctrl+C  Exiting safely...")
            raise KeyboardInterrupt("Mujoco Robot Exiting")

        signal.signal(signal.SIGINT, signal_handler)

        self.decimation = cfg.simulator.config.sim.control_decimation
        self.sim_dt = 1 / cfg.simulator.config.sim.fps
        assert self.dt == self.decimation * self.sim_dt
        # self._subtimer = 0

        self.generated_grasp_scene = generate_grasp_scene(cfg)
        xml_path = (
            str(self.generated_grasp_scene.xml_path)
            if self.generated_grasp_scene is not None
            else os.path.join(cfg.robot.asset.asset_root, cfg.robot.asset.xml_file)
        )
        self._loaded_xml_path = str(xml_path)
        self._is_g1_hand = bool(
            getattr(self, "_is_g1_hand", False)
        ) or "g1_with_hand" in os.path.basename(self._loaded_xml_path)
        configured_robot_type = (
            str(getattr(getattr(cfg.robot, "asset", None), "robot_type", "")).strip().lower()
        )
        self._is_g1_robot = bool(
            configured_robot_type.startswith("g1")
            or "g1" in os.path.basename(self._loaded_xml_path).lower()
        )
        self.model = mujoco.MjModel.from_xml_path(xml_path)  # type: ignore
        runtime_profile = os.environ.get("G1_MUJOCO_RUNTIME_PROFILE", "").strip()
        if runtime_profile:
            from humanoidverse.deploy_gripper.g1_mujoco_runtime_contract import (
                apply_mujoco_runtime_profile,
            )

            runtime_contract = apply_mujoco_runtime_profile(self.model, runtime_profile)
            logger.info(
                "Applied G1 MuJoCo runtime profile {}: {}",
                runtime_profile,
                runtime_contract,
            )
        elif os.environ.get("G1_CONTACT_DISABLE_NATIVECCD", "false").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
            logger.info("Contact detection: libccd (native CCD disabled by bottle profile)")
        print("XML", xml_path)
        self.scene_geom_ids = set()
        self.scene_body_ids = set()
        self._runtime_pad_geom_names = tuple(ALL_PAD_GEOMS)
        if self.generated_grasp_scene is not None:
            self._runtime_pad_geom_names = tuple(self.generated_grasp_scene.all_pad_geom_names)
            for geom_name in self.generated_grasp_scene.scene_geom_names:
                geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
                if geom_id >= 0:
                    self.scene_geom_ids.add(int(geom_id))
            for body_name in self.generated_grasp_scene.scene_body_names:
                body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
                if body_id >= 0:
                    self.scene_body_ids.add(int(body_id))
        self._configure_runtime_collisions()
        self._make_control_joint_mappings()

        # 输出所有body名称用于debug
        print("=== Body Names Debug ===")
        for i in range(self.model.nbody):
            body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            print(f"Body {i}: {body_name}")
        print("========================")

        # Create body name to index mapping for ordered body selection
        if hasattr(self, "body_names") and self.body_names is not None:
            self.body_indices = []
            for body_name in self.body_names:
                try:
                    body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
                    self.body_indices.append(body_id)
                except:
                    logger.warning(f"Body name '{body_name}' not found in MuJoCo model")
            self.body_indices = np.array(self.body_indices)
            logger.info(f"Body indices for ordered selection: {self.body_indices}")
        else:
            logger.warning("No body_names found in config, using default [1:] indexing")
            self.body_indices = None

        self._ref_motion_edges = []
        self._ref_motion_base_marker_count = 0
        self._motion_ref_geom_capacity_warned = False

        if "extend_config" in self.cfg.robot.motion:
            extend_parent_ids, extend_pos, extend_rot = [], [], []
            humanoid_type = getattr(self.cfg.robot.motion, "humanoid_type", None)
            extend_rot_correction = resolve_current_extend_rot_corrections_wxyz(
                self.cfg.robot.motion.extend_config,
                humanoid_type=humanoid_type,
            )
            for extend_config in self.cfg.robot.motion.extend_config:
                parent_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_BODY, extend_config["parent_name"]
                )
                extend_parent_ids.append(parent_id)
                extend_pos.append(extend_config["pos"])
                extend_rot.append(extend_config["rot"])
            self.extend_body_parent_ids = np.array(extend_parent_ids)
            self.extend_pos = torch.tensor(extend_pos, dtype=torch.float32)
            self.extend_rot_wxyz = torch.tensor(extend_rot, dtype=torch.float32)
            self.extend_rot_xyzw = self.extend_rot_wxyz[:, [1, 2, 3, 0]]
            self.extend_curr_rot_correction_wxyz = torch.tensor(
                extend_rot_correction, dtype=torch.float32
            )
            self.extend_curr_rot_correction_xyzw = self.extend_curr_rot_correction_wxyz[
                :, [1, 2, 3, 0]
            ]
        self._initialize_reference_override_scene_cache()
        self._build_ref_motion_visualization_topology()
        self.data = mujoco.MjData(self.model)  # type: ignore
        self._replay_recorder = (
            MujocoReplayRecorder(
                model=self.model,
                data=self.data,
                cfg=cfg,
                loaded_xml_path=self._loaded_xml_path,
            )
            if self._is_g1_robot
            else None
        )
        if self._replay_recorder is not None and self._replay_recorder.enabled:
            logger.info(
                "G1 renderer-free replay capture enabled: {}",
                self._replay_recorder.output_path,
            )
        self._groot_spatial_ego_renderer = None
        self._initialize_groot_spatial_scene_object_recording()
        self._initialize_fall_detection()

        self.model.opt.timestep = self.sim_dt
        print("timestep", self.model.opt.timestep)
        if cfg.deploy.render:
            self.is_render = True
            if cfg.__contains__("recording") and cfg.recording:
                self.is_recording = True
            self._make_viewer()
            # 初始化力矩显示窗口（需在 _make_buffer / Reset 之后，kp/kd/tau_limit 已就绪）
        else:
            self.is_render = False

        self.num_ctrl = self.data.ctrl.shape[0]
        expected_num_ctrl = self.num_actions + (
            self.extra_control_num if getattr(self, "extra_control_enabled", False) else 0
        )
        assert self.num_ctrl == expected_num_ctrl, (
            f"Number of control DOFs {self.num_ctrl} does not match expected controls {expected_num_ctrl}"
        )

        # noise init
        if self.RAND_IMU:
            if self.noise_imu_type == "ou":
                sigma = np.sqrt(2 * self.noise_imu_ou_theta)
                theta = self.noise_imu_ou_theta
            elif self.noise_imu_type == "white":
                sigma = 1
                theta = 0
            else:
                raise ValueError(f"Invalid noise type: {self.noise_imu_type}")
            self.noise_imu = noise_process_dict[self.noise_imu_type](
                (6,), mu=0, sigma=sigma, theta=theta, dt=self.sim_dt
            )

            # self.noise_imu = noise_process_dict['empty']((3,))
            # self.noise_imu = noise_process_dict['ou']((3,), mu=0, sigma=250*np.sqrt(0.02), theta=25, dt=self.sim_dt)
            # self.noise_imu = noise_process_dict['ou']((3,), mu=0, sigma=250, theta=25, dt=self.sim_dt)

            # self.noise_imu = noise_process_dict['ou']((6,), mu=0, sigma=1, theta=0.15, dt=self.sim_dt)
            # self.noise_imu = noise_process_dict['white']((6,), mu=0, sigma=1.825)

            # self.noise_imu = noise_process_dict['ou']((6,), mu=0, sigma=np.sqrt(2*3), theta=3, dt=self.sim_dt)
            # self.noise_imu = noise_process_dict['white']((6,), mu=0, sigma=1)

            # self.noise_imu = noise_process_dict['ou']((3,), mu=0, sigma=np.sqrt(250), theta=25, dt=self.sim_dt)
            # self.noise_imu = noise_process_dict['white']((3,), mu=0, sigma=35.355)
            # self.noise_imu = noise_process_dict['white']((3,), mu=0, sigma=5)
            # self.noise_imu = noise_process_dict['white']((3,), mu=0, sigma=2.236)
            print(self.noise_imu)
            # print('OUProcess', 'mu', self.noise_imu.mu, 'sigma', self.noise_imu.sigma, 'theta', self.noise_imu.theta, 'dt', self.noise_imu.dt)
            # self.noise_imu = noise_process_dict[self.noise_imu_type]((2,), mu=0, sigma=1.0, theta=self.noise_imu_omega, dt=self.sim_dt)

        if self.RAND_RADIAL:
            self._radial_perturbation = RadialPerturbation(sigma=0.03, kappa=100)
            self.radial_perturbation = lambda x: (
                self._radial_perturbation(torch.from_numpy(x).reshape(1, -1)).numpy().reshape(-1)
            )

        logger.info("Initializing Mujoco Robot")
        logger.info("Task Name: {}".format(cfg.log_task_name))
        logger.info("Robot Type: {}".format(cfg.robot.asset.robot_type))

        logger.info(f"decimation: {self.decimation}, sim_dt: {self.sim_dt}, dt: {self.dt}")
        logger.info(f"xml_file: {xml_path}")
        # print(self.decimation, self.sim_dt, self.dt)

        self.Reset()
        self.log_control_alignment()

        # 验证DOF顺序
        self.verify_dof_order()

        # 初始化力矩显示（render 模式下）
        if self.is_render:
            # 从 MuJoCo 模型中提取执行器名称（actuator name）
            actuator_names = []
            for i in range(self.model.nu):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                actuator_names.append(name if name else f"act_{i}")
            # self._init_torque_display(
            #     num_dofs=self.num_actions,
            #     tau_limit=self.tau_limit,
            #     joint_names=actuator_names[:self.num_actions],
            # )

        mujoco.mj_step(self.model, self.data)  # type: ignore
        self._capture_replay_step(stage="initialized", has_object=False)

        web_ui_flag = (
            str(OmegaConf.select(cfg, "deploy.web_ui.enabled", default=False)).strip().lower()
        )
        if web_ui_flag in {"1", "true", "yes", "on"}:
            from humanoidverse.deploy_gripper.kimodo_planning_execution import (
                URCIKimodoPlanningExecutionUI,
            )

            self._web_ui = URCIKimodoPlanningExecutionUI(self)

    def _configure_runtime_collisions(self):
        # Keep the MJCF-authored masks before applying the generic robot/world
        # routing below.  Some task scenes intentionally replace a native
        # finger collider with one fitted primitive by setting the former to
        # 0/0.  The broad robot remask must not erase that per-link ownership:
        # doing so creates two overlapping contact manifolds during closure.
        authored_geom_contype = np.asarray(self.model.geom_contype, dtype=np.int32).copy()
        authored_geom_conaffinity = np.asarray(self.model.geom_conaffinity, dtype=np.int32).copy()
        # Only geoms in the floating-base robot subtree are robot geoms.
        # Treating every non-world body as robot also remasks MJCF-authored
        # free objects (for example Task19's bottle) from world 2/1 to robot
        # 1/2. Two 1/2 geoms cannot collide with one another, so the fingers
        # could visibly pass through the bottle despite correct native-hand
        # geometry. Scene-injected objects avoided this by being listed in
        # ``scene_geom_ids``; authored objects need the same semantic split.
        floating_joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "floating_base_joint",
        )
        if floating_joint_id < 0:
            raise ValueError(
                "Runtime collision setup requires floating_base_joint to "
                "identify the robot body subtree"
            )
        floating_body_id = int(self.model.jnt_bodyid[floating_joint_id])
        robot_body_mask = np.zeros(int(self.model.nbody), dtype=bool)
        robot_body_mask[floating_body_id] = True
        for body_id in range(floating_body_id + 1, int(self.model.nbody)):
            parent_id = int(self.model.body_parentid[body_id])
            robot_body_mask[body_id] = bool(robot_body_mask[parent_id])
        robot_geom_mask = robot_body_mask[np.asarray(self.model.geom_bodyid, dtype=np.int64)]
        if self.scene_geom_ids:
            scene_geom_mask = np.zeros(self.model.ngeom, dtype=bool)
            scene_geom_mask[list(self.scene_geom_ids)] = True
            robot_geom_mask = np.logical_and(robot_geom_mask, np.logical_not(scene_geom_mask))
        # Preserve isolated task-specific masks. This full-foot proxy uses a
        # dedicated bit so it collides with the Task 10 pedal and the Task10
        # bin exterior, but not the floor, table, or ordinary robot geometry.
        task10_sole_geom_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "task10_right_sole_pedal_collision",
        )
        task10_pedal_geom_masks = {}
        task10_pedal_geom_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "task10_trash_pedal_geom",
        )
        if task10_pedal_geom_id >= 0:
            task10_pedal_geom_masks[int(task10_pedal_geom_id)] = (2, 31)
        task10_pedal_geom_ids = list(task10_pedal_geom_masks)
        # Imported Task10 trash geoms live in the base MJCF, not in
        # `scene_geom_ids`. Preserve their authored masks instead of bulk
        # remasking them as robot geoms. The old behavior changed shell/lid
        # 1/1 masks to 1/2 and disabled every robot/bin contact. This also
        # keeps intentionally disabled baked hulls and linkage visuals at 0/0.
        task10_trash_geom_masks: dict[int, tuple[int, int]] = {}
        task10_trash_exterior_geom_ids: list[int] = []
        for geom_id in range(int(self.model.ngeom)):
            geom_name = (
                mujoco.mj_id2name(
                    self.model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    geom_id,
                )
                or ""
            )
            if not (
                geom_name.startswith("step_trash_can_") or geom_name.startswith("task10_trash_")
            ):
                continue
            task10_trash_geom_masks[int(geom_id)] = (
                int(self.model.geom_contype[geom_id]),
                int(self.model.geom_conaffinity[geom_id]),
            )
            if geom_name == "step_trash_can_lid_proxy_collision" or (
                geom_name.startswith("task10_trash_bin_") and geom_name.endswith("_collision")
            ):
                task10_trash_geom_masks[int(geom_id)] = (32, 19)
                task10_trash_exterior_geom_ids.append(int(geom_id))
        # Task17 and Task18 assets are authored directly into the runtime MJCF
        # rather than injected through scene_geom_ids. They are world objects,
        # not robot geoms: preserving their original 1/1 collision masks is
        # required for the robot's 1/2 hand geoms to contact them.
        authored_task_scene_geom_ids: list[int] = []
        for geom_id in range(int(self.model.ngeom)):
            geom_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            if geom_name.startswith(
                (
                    "storage_box_",
                    "primitive_round_table_",
                    "infinigen_door_1013_",
                    "task18_",
                )
            ):
                authored_task_scene_geom_ids.append(int(geom_id))
        for isolated_geom_id in (
            task10_sole_geom_id,
            *task10_pedal_geom_ids,
            *task10_trash_geom_masks,
            *authored_task_scene_geom_ids,
        ):
            if isolated_geom_id >= 0:
                robot_geom_mask[isolated_geom_id] = False
        robot_geom_ids = np.nonzero(robot_geom_mask)[0]
        self.model.geom_contype[robot_geom_ids] = 1
        self.model.geom_conaffinity[robot_geom_ids] = 2
        if self.generated_grasp_scene is not None:
            for pad_name in getattr(self, "_runtime_pad_geom_names", ALL_PAD_GEOMS):
                geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, pad_name)
                if geom_id >= 0:
                    self.model.geom_contype[geom_id] = 1
                    self.model.geom_conaffinity[geom_id] = 2
        # Task 10's 4.9 cm bottle already fits the native G1 finger collision
        # meshes.  Layering the auxiliary pad proxies over those meshes creates
        # two simultaneous contact manifolds on each finger and can eject the
        # bottle before the physical bilateral-contact gate completes.  Keep
        # this opt-in and target-scoped: ordinary grasp scenes continue using
        # the dedicated pads, while Task 10 uses exactly the rendered/native
        # hand geometry that visually encloses the bottle.
        native_hand_contact_only = str(
            os.environ.get("PICK_PLACE_NATIVE_HAND_CONTACT_ONLY", "false")
        ).strip().lower() in {"1", "true", "yes", "on"}
        pad_only_grasp_contact = str(
            os.environ.get("PICK_PLACE_PAD_ONLY_GRASP_CONTACT", "false")
        ).strip().lower() in {"1", "true", "yes", "on"}
        if native_hand_contact_only and pad_only_grasp_contact:
            raise ValueError(
                "PICK_PLACE_NATIVE_HAND_CONTACT_ONLY and "
                "PICK_PLACE_PAD_ONLY_GRASP_CONTACT are mutually exclusive"
            )
        if native_hand_contact_only:
            gripper_side = str(os.environ.get("GRIPPER_SIDE", "right")).strip().lower()
            native_hand_all_sides = str(
                os.environ.get("PICK_PLACE_NATIVE_HAND_CONTACT_ALL_SIDES", "false")
            ).strip().lower() in {"1", "true", "yes", "on"}
            active_hand_sides = ("left", "right") if native_hand_all_sides else (gripper_side,)
            target_object_name = str(os.environ.get("TARGET_OBJECT_NAME", "")).strip()
            # Bottle profiles are also used with MJCF-authored scenes, not
            # only with ``generate_grasp_scene``.  Apply their explicit solver
            # contract to the compiled model here; previously these env values
            # were silently ignored for Task2 because its <option> was already
            # baked into the XML.
            solver_noslip_iterations = int(
                os.environ.get(
                    "GROOT_SPATIAL_GRASP_NOSLIP_ITERATIONS",
                    str(int(self.model.opt.noslip_iterations)),
                )
            )
            solver_impratio = float(
                os.environ.get(
                    "GROOT_SPATIAL_GRASP_IMPRATIO",
                    str(float(self.model.opt.impratio)),
                )
            )
            solver_cone_name = (
                str(
                    os.environ.get(
                        "GROOT_SPATIAL_GRASP_CONE",
                        "elliptic"
                        if int(self.model.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC)
                        else "pyramidal",
                    )
                )
                .strip()
                .lower()
            )
            if solver_noslip_iterations < 0:
                raise ValueError("GROOT_SPATIAL_GRASP_NOSLIP_ITERATIONS must be non-negative")
            if not np.isfinite(solver_impratio) or solver_impratio <= 0.0:
                raise ValueError("GROOT_SPATIAL_GRASP_IMPRATIO must be finite and positive")
            if solver_cone_name not in {"elliptic", "pyramidal"}:
                raise ValueError("GROOT_SPATIAL_GRASP_CONE must be elliptic or pyramidal")
            self.model.opt.noslip_iterations = solver_noslip_iterations
            self.model.opt.impratio = solver_impratio
            self.model.opt.cone = (
                mujoco.mjtCone.mjCONE_ELLIPTIC
                if solver_cone_name == "elliptic"
                else mujoco.mjtCone.mjCONE_PYRAMIDAL
            )
            native_friction_text = os.environ.get(
                "PICK_PLACE_NATIVE_HAND_FRICTION",
                os.environ.get("PICK_PLACE_FINGER_FRICTION", "[1.8,0.03,0.001]"),
            ).strip()
            try:
                native_friction_value = json.loads(native_friction_text)
                native_friction = np.asarray(native_friction_value, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    "PICK_PLACE_NATIVE_HAND_FRICTION must be a JSON 3-vector, "
                    f"got {native_friction_text!r}"
                ) from exc
            if (
                native_friction.shape != (3,)
                or not np.isfinite(native_friction).all()
                or np.any(native_friction < 0.0)
            ):
                raise ValueError(
                    "PICK_PLACE_NATIVE_HAND_FRICTION must contain three finite, "
                    f"non-negative values, got {native_friction.tolist()}"
                )
            native_contact_solref_text = os.environ.get(
                "PICK_PLACE_NATIVE_HAND_CONTACT_SOLREF", ""
            ).strip()
            native_contact_solimp_text = os.environ.get(
                "PICK_PLACE_NATIVE_HAND_CONTACT_SOLIMP", ""
            ).strip()
            native_contact_margin_text = os.environ.get(
                "PICK_PLACE_NATIVE_HAND_CONTACT_MARGIN", ""
            ).strip()
            native_contact_condim_text = os.environ.get(
                "PICK_PLACE_NATIVE_HAND_CONTACT_CONDIM", ""
            ).strip()

            def _parse_native_contact_vector(
                env_name: str,
                text: str,
                expected_size: int,
            ) -> np.ndarray | None:
                if not text:
                    return None
                try:
                    value = np.asarray(json.loads(text), dtype=np.float64).reshape(-1)
                except (TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"{env_name} must be a JSON {expected_size}-vector, got {text!r}"
                    ) from exc
                if value.shape != (expected_size,) or not np.isfinite(value).all():
                    raise ValueError(
                        f"{env_name} must contain {expected_size} finite values, "
                        f"got {value.tolist()}"
                    )
                return value

            native_contact_solref = _parse_native_contact_vector(
                "PICK_PLACE_NATIVE_HAND_CONTACT_SOLREF",
                native_contact_solref_text,
                2,
            )
            native_contact_solimp = _parse_native_contact_vector(
                "PICK_PLACE_NATIVE_HAND_CONTACT_SOLIMP",
                native_contact_solimp_text,
                3,
            )
            native_contact_margin = (
                float(native_contact_margin_text) if native_contact_margin_text else None
            )
            native_contact_condim = (
                int(native_contact_condim_text) if native_contact_condim_text else None
            )
            if native_contact_margin is not None and (
                not np.isfinite(native_contact_margin) or native_contact_margin < 0.0
            ):
                raise ValueError(
                    "PICK_PLACE_NATIVE_HAND_CONTACT_MARGIN must be finite and "
                    f"non-negative, got {native_contact_margin_text!r}"
                )
            if native_contact_condim is not None and native_contact_condim not in {1, 3, 4, 6}:
                raise ValueError(
                    "PICK_PLACE_NATIVE_HAND_CONTACT_CONDIM must be one of "
                    f"1, 3, 4, or 6, got {native_contact_condim}"
                )
            target_body_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_BODY,
                f"scene_{target_object_name}",
            )
            target_contact_geom_ids: list[int] = []
            target_contact_geom_names: list[str] = []
            if target_body_id >= 0:
                for target_geom_id in range(int(self.model.ngeom)):
                    if int(self.model.geom_bodyid[target_geom_id]) != target_body_id:
                        continue
                    if not (
                        int(self.model.geom_contype[target_geom_id])
                        or int(self.model.geom_conaffinity[target_geom_id])
                    ):
                        continue
                    if native_contact_solref is not None:
                        self.model.geom_solref[target_geom_id] = native_contact_solref
                    if native_contact_solimp is not None:
                        self.model.geom_solimp[target_geom_id, :3] = native_contact_solimp
                    if native_contact_margin is not None:
                        self.model.geom_margin[target_geom_id] = native_contact_margin
                    if native_contact_condim is not None:
                        self.model.geom_condim[target_geom_id] = native_contact_condim
                    target_contact_geom_ids.append(int(target_geom_id))
                    target_contact_geom_names.append(
                        mujoco.mj_id2name(
                            self.model,
                            mujoco.mjtObj.mjOBJ_GEOM,
                            target_geom_id,
                        )
                        or f"target:geom{target_geom_id}"
                    )
            disabled_pad_geom_ids: list[int] = []
            disabled_pad_geom_names: list[str] = []
            for pad_name in getattr(self, "_runtime_pad_geom_names", ALL_PAD_GEOMS):
                if not any(side and side in str(pad_name).lower() for side in active_hand_sides):
                    continue
                geom_id = mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    pad_name,
                )
                if geom_id < 0:
                    continue
                self.model.geom_contype[geom_id] = 0
                self.model.geom_conaffinity[geom_id] = 0
                disabled_pad_geom_ids.append(int(geom_id))
                disabled_pad_geom_names.append(str(pad_name))
            # The Task10 launchers intentionally disable auxiliary pads and use
            # the rendered/native hand meshes for physical grasping.  The
            # configured pad friction therefore used to be silently ignored,
            # leaving those native contacts at MuJoCo's default coefficient.
            # Apply the same task-scoped friction to the active finger/thumb
            # meshes (and native palm mesh) without changing their geometry.
            native_hand_geom_ids: list[int] = []
            native_hand_geom_names: list[str] = []
            disabled_native_visual_geom_ids: list[int] = []
            disabled_native_visual_geom_names: list[str] = []
            disabled_authored_inactive_geom_ids: list[int] = []
            disabled_authored_inactive_geom_names: list[str] = []
            calibrated_pad_body_ids = {
                int(self.model.geom_bodyid[candidate_geom_id])
                for candidate_geom_id in range(int(self.model.ngeom))
                if any(
                    (
                        mujoco.mj_id2name(
                            self.model,
                            mujoco.mjtObj.mjOBJ_GEOM,
                            candidate_geom_id,
                        )
                        or ""
                    ).startswith(f"g1_{candidate_side}_")
                    and "_pad"
                    in (
                        mujoco.mj_id2name(
                            self.model,
                            mujoco.mjtObj.mjOBJ_GEOM,
                            candidate_geom_id,
                        )
                        or ""
                    )
                    for candidate_side in active_hand_sides
                )
            }
            for geom_id in range(int(self.model.ngeom)):
                if geom_id in disabled_pad_geom_ids:
                    continue
                body_name = (
                    mujoco.mj_id2name(
                        self.model,
                        mujoco.mjtObj.mjOBJ_BODY,
                        int(self.model.geom_bodyid[geom_id]),
                    )
                    or ""
                )
                geom_name = (
                    mujoco.mj_id2name(
                        self.model,
                        mujoco.mjtObj.mjOBJ_GEOM,
                        geom_id,
                    )
                    or ""
                )
                mesh_name = ""
                if int(self.model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                    mesh_id = int(self.model.geom_dataid[geom_id])
                    if mesh_id >= 0:
                        mesh_name = (
                            mujoco.mj_id2name(
                                self.model,
                                mujoco.mjtObj.mjOBJ_MESH,
                                mesh_id,
                            )
                            or ""
                        )
                is_native_finger = any(
                    body_name.startswith(f"{side}_hand_") for side in active_hand_sides
                )
                is_native_palm = any(
                    body_name == f"{side}_wrist_yaw_link"
                    and (
                        geom_name
                        in {
                            f"g1_{side}_palm_native_collision",
                            f"g1_{side}_palm_pad",
                        }
                        or mesh_name == f"{side}_hand_palm_link"
                    )
                    for side in active_hand_sides
                )
                if not (is_native_finger or is_native_palm):
                    continue
                # Collision setup above deliberately enables robot geoms as a
                # broad class.  Restore the real-hand asset's intended split:
                # group=0 is the physical single mesh and group=1 is only its
                # rendered duplicate.  Leaving both active creates two
                # coincident contact manifolds, defeating native-hand-only.
                if int(self.model.geom_group[geom_id]) == 1:
                    self.model.geom_contype[geom_id] = 0
                    self.model.geom_conaffinity[geom_id] = 0
                    disabled_native_visual_geom_ids.append(int(geom_id))
                    disabled_native_visual_geom_names.append(
                        geom_name or f"{body_name}:geom{geom_id}"
                    )
                    continue
                # The generic robot remask above changes every robot geom to
                # 1/2, including group-0 geoms that the authored MJCF had
                # deliberately disabled.  Task2 uses that exact mechanism to
                # replace each right native finger mesh/box with one fitted
                # link-local box.  Preserve the authored selection here so a
                # finger body can never expose both coincident surfaces.
                is_native_finger_fallback = (
                    body_name.startswith(tuple(f"{side}_hand_" for side in active_hand_sides))
                    and int(self.model.geom_group[geom_id]) == 0
                    and int(self.model.geom_bodyid[geom_id]) not in calibrated_pad_body_ids
                )
                if not is_native_finger_fallback and not (
                    int(authored_geom_contype[geom_id]) or int(authored_geom_conaffinity[geom_id])
                ):
                    self.model.geom_contype[geom_id] = 0
                    self.model.geom_conaffinity[geom_id] = 0
                    disabled_authored_inactive_geom_ids.append(int(geom_id))
                    disabled_authored_inactive_geom_names.append(
                        geom_name or f"{body_name}:geom{geom_id}"
                    )
                    continue
                if is_native_finger_fallback:
                    self.model.geom_contype[geom_id] = 1
                    self.model.geom_conaffinity[geom_id] = 2
                if not (
                    int(self.model.geom_contype[geom_id])
                    or int(self.model.geom_conaffinity[geom_id])
                ):
                    continue
                self.model.geom_friction[geom_id] = native_friction
                # With auxiliary pad-object pairs disabled, MuJoCo mixes the
                # two participating geoms' solver parameters.  Applying the
                # compliant values only to the bottle therefore mixed them
                # with the native hand's near-rigid XML defaults.  Mirror the
                # requested values onto the active native physical mesh so the
                # effective native-hand/object contact has the exact intended
                # stiffness and impedance.
                if native_contact_solref is not None:
                    self.model.geom_solref[geom_id] = native_contact_solref
                if native_contact_solimp is not None:
                    self.model.geom_solimp[geom_id, :3] = native_contact_solimp
                if native_contact_margin is not None:
                    self.model.geom_margin[geom_id] = native_contact_margin
                if native_contact_condim is not None:
                    self.model.geom_condim[geom_id] = native_contact_condim
                native_hand_geom_ids.append(int(geom_id))
                native_hand_geom_names.append(geom_name or f"{body_name}:geom{geom_id}")
            # Fail closed if any articulated finger link still has zero or
            # multiple physical manifolds.  This checks the compiled runtime
            # model after all broad masks have been applied, not merely the
            # source XML, which is where the duplicate-contact regression
            # escaped the earlier static test.
            active_finger_geoms_by_body: dict[str, list[str]] = {}
            for side in active_hand_sides:
                for digit, link_indices in (
                    ("thumb", (0, 1, 2)),
                    ("index", (0, 1)),
                    ("middle", (0, 1)),
                ):
                    for link_index in link_indices:
                        body_name = f"{side}_hand_{digit}_{link_index}_link"
                        body_id = mujoco.mj_name2id(
                            self.model,
                            mujoco.mjtObj.mjOBJ_BODY,
                            body_name,
                        )
                        if body_id < 0:
                            raise ValueError(
                                f"Native-hand collision ownership requires body {body_name!r}"
                            )
                        active_names: list[str] = []
                        for candidate_geom_id in range(int(self.model.ngeom)):
                            if int(self.model.geom_bodyid[candidate_geom_id]) != body_id:
                                continue
                            if not (
                                int(self.model.geom_contype[candidate_geom_id])
                                or int(self.model.geom_conaffinity[candidate_geom_id])
                            ):
                                continue
                            candidate_name = (
                                mujoco.mj_id2name(
                                    self.model,
                                    mujoco.mjtObj.mjOBJ_GEOM,
                                    candidate_geom_id,
                                )
                                or f"{body_name}:geom{candidate_geom_id}"
                            )
                            active_names.append(candidate_name)
                        active_finger_geoms_by_body[body_name] = active_names
                        if len(active_names) != 1:
                            raise RuntimeError(
                                "Each articulated hand link must have exactly "
                                "one physical collision manifold after runtime "
                                f"routing; {body_name} has {active_names}"
                            )
            disabled_pad_geom_id_set = set(disabled_pad_geom_ids)
            disabled_pair_ids: list[int] = []
            for pair_id in range(int(self.model.npair)):
                geom1_id = int(self.model.pair_geom1[pair_id])
                geom2_id = int(self.model.pair_geom2[pair_id])
                pair_geom_ids = (geom1_id, geom2_id)
                has_pad = any(geom_id in disabled_pad_geom_id_set for geom_id in pair_geom_ids)
                has_target = target_body_id >= 0 and any(
                    int(self.model.geom_bodyid[geom_id]) == target_body_id
                    for geom_id in pair_geom_ids
                )
                if not has_pad or (not native_hand_all_sides and not has_target):
                    continue
                # Explicit pairs override geom masks.  A large positive gap
                # leaves the compiled pair intact for diagnostics but makes it
                # inactive, so only the native hand mesh can exert force.
                self.model.pair_gap[pair_id] = 1.0e6
                disabled_pair_ids.append(int(pair_id))
            self._native_hand_only_grasp_contact_config = {
                "target_object_name": target_object_name,
                "target_body_id": int(target_body_id),
                "target_contact_geom_ids": target_contact_geom_ids,
                "target_contact_geom_names": target_contact_geom_names,
                "gripper_side": gripper_side,
                "active_hand_sides": list(active_hand_sides),
                "all_sides": bool(native_hand_all_sides),
                "disabled_pad_geom_ids": disabled_pad_geom_ids,
                "disabled_pad_geom_names": disabled_pad_geom_names,
                "disabled_pair_ids": disabled_pair_ids,
                "disabled_native_visual_geom_ids": (disabled_native_visual_geom_ids),
                "disabled_native_visual_geom_names": (disabled_native_visual_geom_names),
                "disabled_authored_inactive_geom_ids": (disabled_authored_inactive_geom_ids),
                "disabled_authored_inactive_geom_names": (disabled_authored_inactive_geom_names),
                "active_finger_geoms_by_body": active_finger_geoms_by_body,
                "native_hand_geom_ids": native_hand_geom_ids,
                "native_hand_geom_names": native_hand_geom_names,
                "native_hand_friction": native_friction.tolist(),
                "native_hand_contact_solref": (
                    None if native_contact_solref is None else native_contact_solref.tolist()
                ),
                "native_hand_contact_solimp": (
                    None if native_contact_solimp is None else native_contact_solimp.tolist()
                ),
                "native_hand_contact_margin": native_contact_margin,
                "native_hand_contact_condim": native_contact_condim,
                "solver_noslip_iterations": solver_noslip_iterations,
                "solver_impratio": solver_impratio,
                "solver_cone": solver_cone_name,
            }
            logger.info(
                "Using native-hand-only grasp contact for object {}: sides={}, "
                "disabled native visual copies={}, disabled auxiliary pads={}, "
                "disabled authored-inactive physical geoms={}, "
                "disabled explicit pairs={}, native friction={} on {} geoms, "
                "native contact solref={}, solimp={}, margin={}, condim={}, "
                "target contact geoms={}, solver noslip={}, impratio={}, cone={}",
                target_object_name,
                list(active_hand_sides),
                disabled_native_visual_geom_names,
                disabled_pad_geom_names,
                disabled_authored_inactive_geom_names,
                disabled_pair_ids,
                native_friction.tolist(),
                len(native_hand_geom_ids),
                None if native_contact_solref is None else native_contact_solref.tolist(),
                None if native_contact_solimp is None else native_contact_solimp.tolist(),
                native_contact_margin,
                native_contact_condim,
                target_contact_geom_names,
                solver_noslip_iterations,
                solver_impratio,
                solver_cone_name,
            )
        elif pad_only_grasp_contact:
            gripper_side = str(os.environ.get("GRIPPER_SIDE", "right")).strip().lower()
            selected_pad_geom_ids: list[int] = []
            selected_pad_geom_names: list[str] = []
            selected_pad_body_ids: set[int] = set()
            for pad_name in getattr(self, "_runtime_pad_geom_names", ALL_PAD_GEOMS):
                if gripper_side and gripper_side not in str(pad_name).lower():
                    continue
                geom_id = mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    pad_name,
                )
                if geom_id < 0:
                    continue
                self.model.geom_contype[geom_id] = 1
                self.model.geom_conaffinity[geom_id] = 2
                selected_pad_geom_ids.append(int(geom_id))
                selected_pad_geom_names.append(str(pad_name))
                selected_pad_body_ids.add(int(self.model.geom_bodyid[geom_id]))
            selected_pad_geom_id_set = set(selected_pad_geom_ids)
            disabled_native_geom_ids: list[int] = []
            for geom_id in range(int(self.model.ngeom)):
                if (
                    int(self.model.geom_bodyid[geom_id]) not in selected_pad_body_ids
                    or geom_id in selected_pad_geom_id_set
                ):
                    continue
                if not (
                    int(self.model.geom_contype[geom_id])
                    or int(self.model.geom_conaffinity[geom_id])
                ):
                    continue
                body_name = (
                    mujoco.mj_id2name(
                        self.model,
                        mujoco.mjtObj.mjOBJ_BODY,
                        int(self.model.geom_bodyid[geom_id]),
                    )
                    or ""
                )
                geom_name = (
                    mujoco.mj_id2name(
                        self.model,
                        mujoco.mjtObj.mjOBJ_GEOM,
                        geom_id,
                    )
                    or ""
                )
                # A Task10 palm proxy shares the wrist-yaw body with the wrist
                # shell. Disable only the named native palm mesh; the wrist's
                # own physical collider must remain active. Finger-link bodies
                # retain the original all-native-on-that-link replacement.
                if body_name.endswith("wrist_yaw_link") and geom_name != (
                    f"g1_{gripper_side}_palm_native_collision"
                ):
                    continue
                self.model.geom_contype[geom_id] = 0
                self.model.geom_conaffinity[geom_id] = 0
                disabled_native_geom_ids.append(int(geom_id))
            self._pad_only_grasp_contact_config = {
                "gripper_side": gripper_side,
                "pad_geom_ids": selected_pad_geom_ids,
                "pad_geom_names": selected_pad_geom_names,
                "disabled_native_geom_ids": disabled_native_geom_ids,
            }
            logger.info(
                "Using fitted-pad-only physical grasp contact: side={}, pads={}, "
                "disabled native finger colliders={}",
                gripper_side,
                selected_pad_geom_names,
                disabled_native_geom_ids,
            )
        if task10_sole_geom_id >= 0:
            self.model.geom_contype[task10_sole_geom_id] = 16
            self.model.geom_conaffinity[task10_sole_geom_id] = 0
        for task10_pedal_geom_id, (contype, conaffinity) in task10_pedal_geom_masks.items():
            self.model.geom_contype[task10_pedal_geom_id] = contype
            self.model.geom_conaffinity[task10_pedal_geom_id] = conaffinity
        for task10_trash_geom_id, (contype, conaffinity) in task10_trash_geom_masks.items():
            self.model.geom_contype[task10_trash_geom_id] = contype
            self.model.geom_conaffinity[task10_trash_geom_id] = conaffinity
        self._task10_trash_exterior_geom_ids = tuple(task10_trash_exterior_geom_ids)
        self._task10_pedal_contact_geom_ids = (
            (int(task10_sole_geom_id), tuple(map(int, task10_pedal_geom_ids)))
            if task10_sole_geom_id >= 0 and task10_pedal_geom_ids
            else None
        )
        task10_pedal_joint_name = os.environ.get(
            "TASK10_PEDAL_JOINT_NAME", "task10_trash_pedal_slide"
        ).strip()
        task10_lid_joint_name = os.environ.get(
            "TASK10_LID_JOINT_NAME", "step_trash_can_lid_hinge"
        ).strip()
        task10_pedal_press_sign = float(os.environ.get("TASK10_PEDAL_PRESS_SIGN", "-1.0"))
        task10_pedal_press_scale = float(
            os.environ.get("TASK10_PEDAL_PRESS_SCALE_M_PER_QPOS", "1.0")
        )
        task10_lid_open_sign = float(os.environ.get("TASK10_LID_OPEN_SIGN", "1.0"))
        task10_pedal_joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            task10_pedal_joint_name,
        )
        task10_lid_joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            task10_lid_joint_name,
        )
        self._task10_pedal_contact_joint_qpos_indices = (
            (
                int(self.model.jnt_qposadr[task10_pedal_joint_id]),
                int(self.model.jnt_qposadr[task10_lid_joint_id]),
                float(task10_pedal_press_sign),
                float(task10_pedal_press_scale),
                float(task10_lid_open_sign),
            )
            if task10_pedal_joint_id >= 0 and task10_lid_joint_id >= 0
            else None
        )
        self._task10_pedal_contact_diagnostics = (
            {
                "contact_steps": 0,
                "first_control_step": None,
                "last_control_step": None,
                "max_simultaneous_contacts": 0,
                "max_normal_force_n": 0.0,
                "max_abs_vertical_normal_force_n": 0.0,
                "max_abs_contact_normal_z": 0.0,
                "max_penetration_m": 0.0,
                "max_pedal_press_m": 0.0,
                "max_lid_angle_rad": 0.0,
                "min_contact_z_m": None,
                "max_contact_z_m": None,
            }
            if self._task10_pedal_contact_geom_ids is not None
            else None
        )
        logger.info(
            f"Configured runtime collisions for {len(robot_geom_ids)} robot geoms: "
            "self-collision disabled, robot-vs-world collision enabled."
        )

    def _initialize_fall_detection(self):
        feet_body_names = OmegaConf.select(self.cfg, "robot.feet_body_names", default=[]) or []
        self._allowed_ground_contact_body_ids = set()
        self._allowed_ground_contact_body_names = set()

        # The runtime MJCF can contain articulated scene mechanisms (for
        # example Task 10's pedal and lid) in addition to the robot.  Ground
        # contact from those bodies is world physics, not a robot fall.  Build
        # the exact floating-base subtree once and restrict fall-contact checks
        # to that subtree instead of treating every non-world body as robot.
        floating_joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "floating_base_joint",
        )
        floating_body_id = (
            int(self.model.jnt_bodyid[floating_joint_id]) if floating_joint_id >= 0 else -1
        )
        self._fall_detection_robot_body_ids = set()
        if floating_body_id >= 0:
            for candidate_body_id in range(1, self.model.nbody):
                ancestor = int(candidate_body_id)
                while ancestor > 0 and ancestor != floating_body_id:
                    ancestor = int(self.model.body_parentid[ancestor])
                if ancestor == floating_body_id:
                    self._fall_detection_robot_body_ids.add(int(candidate_body_id))

        for body_id in range(1, self.model.nbody):
            body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
            body_name_lower = body_name.lower()
            if (
                body_name in feet_body_names
                or "toe" in body_name_lower
                or "ankle" in body_name_lower
            ):
                self._allowed_ground_contact_body_ids.add(body_id)
                self._allowed_ground_contact_body_names.add(body_name)

        init_height = float(self.cfg.robot.init_state.pos[2])
        self._fall_reset_min_height = float(
            OmegaConf.select(
                self.cfg, "deploy.fall_reset_min_height", default=max(0.35, init_height * 0.5)
            )
        )
        self._fall_reset_max_abs_roll = float(
            OmegaConf.select(self.cfg, "deploy.fall_reset_max_abs_roll", default=1.05)
        )
        self._fall_reset_max_abs_pitch = float(
            OmegaConf.select(self.cfg, "deploy.fall_reset_max_abs_pitch", default=1.05)
        )
        self._fall_reset_on_non_foot_ground_contact = bool(
            OmegaConf.select(self.cfg, "deploy.fall_reset_on_non_foot_ground_contact", default=True)
        )
        self._log_contacts = bool(OmegaConf.select(self.cfg, "deploy.log_contacts", default=False))

        logger.info(
            "Fall reset thresholds: "
            f"min_height={self._fall_reset_min_height:.3f}, "
            f"max_abs_roll={self._fall_reset_max_abs_roll:.3f}, "
            f"max_abs_pitch={self._fall_reset_max_abs_pitch:.3f}, "
            f"non_foot_ground_contact={self._fall_reset_on_non_foot_ground_contact}"
        )
        logger.info(
            f"Allowed ground-contact bodies: {sorted(name for name in self._allowed_ground_contact_body_names if name)}"
        )

    def _get_robot_world_contact_bodies(self):
        contacts = []
        for contact_idx in range(self.data.ncon):
            contact = self.data.contact[contact_idx]
            geom1 = contact.geom1
            geom2 = contact.geom2
            body1 = int(self.model.geom_bodyid[geom1])
            body2 = int(self.model.geom_bodyid[geom2])
            if body1 == 0 and body2 == 0:
                continue
            if body1 == 0:
                robot_body_id = body2
                robot_geom_id = geom2
                world_geom_id = geom1
            elif body2 == 0:
                robot_body_id = body1
                robot_geom_id = geom1
                world_geom_id = geom2
            else:
                continue
            robot_subtree = getattr(self, "_fall_detection_robot_body_ids", set())
            if robot_subtree and robot_body_id not in robot_subtree:
                continue
            if robot_body_id in self.scene_body_ids:
                continue
            body_name = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, robot_body_id)
                or f"body_{robot_body_id}"
            )
            geom_name = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, robot_geom_id)
                or f"geom_{robot_geom_id}"
            )
            world_geom_name = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, world_geom_id)
                or f"geom_{world_geom_id}"
            )
            contacts.append(
                (robot_body_id, body_name, robot_geom_id, geom_name, world_geom_id, world_geom_name)
            )
        return contacts

    def _get_gripper_object_contact_summary(self, object_name: str, gripper_side: str) -> dict:
        summary = super()._get_gripper_object_contact_summary(object_name, gripper_side)
        object_body_id = self.reference_override_scene_body_ids.get(str(object_name))
        if object_body_id is None:
            return summary
        side = str(gripper_side).strip().lower()
        if getattr(self, "_is_g1_hand", False):
            body_names_by_side = (
                LEFT_G1_GRIPPER_INNER_CONTACT_BODY_NAMES
                if side == "left"
                else RIGHT_G1_GRIPPER_INNER_CONTACT_BODY_NAMES
            )
        else:
            body_names_by_side = (
                LEFT_GRIPPER_INNER_CONTACT_BODY_NAMES
                if side == "left"
                else RIGHT_GRIPPER_INNER_CONTACT_BODY_NAMES
            )
        if not hasattr(self, "_gripper_inner_contact_body_ids"):
            self._gripper_inner_contact_body_ids = {}
        if side not in self._gripper_inner_contact_body_ids:
            side_body_ids = {}
            for group_name, body_names in body_names_by_side.items():
                body_ids = set()
                for body_name in body_names:
                    body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
                    if body_id >= 0:
                        body_ids.add(int(body_id))
                side_body_ids[group_name] = body_ids
            self._gripper_inner_contact_body_ids[side] = side_body_ids
        side_body_ids = self._gripper_inner_contact_body_ids[side]
        summary["available"] = True
        details = []
        all_object_contacts = []
        total_normal_force = 0.0
        for contact_idx in range(self.data.ncon):
            contact = self.data.contact[contact_idx]
            body1 = int(self.model.geom_bodyid[contact.geom1])
            body2 = int(self.model.geom_bodyid[contact.geom2])
            if object_body_id not in (body1, body2):
                continue
            other_body_id = body2 if body1 == object_body_id else body1
            object_geom_id = int(contact.geom1) if body1 == object_body_id else int(contact.geom2)
            other_geom_id = int(contact.geom2) if body1 == object_body_id else int(contact.geom1)
            matched_groups = []
            if other_body_id in side_body_ids.get("narrow", set()):
                summary["narrow"] = True
                matched_groups.append("narrow")
            if other_body_id in side_body_ids.get("wide", set()):
                summary["wide"] = True
                matched_groups.append("wide")
            other_body_name = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, other_body_id)
                or f"body_{other_body_id}"
            )
            object_geom_name = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, object_geom_id)
                or f"geom_{object_geom_id}"
            )
            other_geom_name = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other_geom_id)
                or f"geom_{other_geom_id}"
            )
            contact_force = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(self.model, self.data, contact_idx, contact_force)
            normal_force = abs(float(contact_force[0]))
            contact_detail = {
                "contact_index": int(contact_idx),
                "robot_body_id": int(other_body_id),
                "robot_body_name": str(other_body_name),
                "object_geom_name": str(object_geom_name),
                "other_geom_name": str(other_geom_name),
                "groups": matched_groups,
                "distance_m": float(contact.dist),
                "normal_force_n": normal_force,
            }
            all_object_contacts.append(contact_detail)
            if not matched_groups:
                continue
            total_normal_force += normal_force
            details.append(contact_detail)
        summary["both_sides"] = bool(summary["narrow"] and summary["wide"])
        summary["contact_count"] = int(len(details))
        summary["total_normal_force_n"] = float(total_normal_force)
        summary["details"] = details
        summary["all_object_contact_count"] = int(len(all_object_contacts))
        summary["unmatched_object_contact_count"] = int(len(all_object_contacts) - len(details))
        summary["all_object_contacts"] = all_object_contacts
        return summary

    def get_auto_reset_reason(self) -> Optional[str]:
        # Runtime task failures (for example, loss of a physical grasp) are
        # queued by RuntimeCoreMixin.request_auto_reset().  MujocoRobot also
        # owns the fall/contact guards below, so this override must consume
        # the queued task reason before evaluating simulator-level guards.
        # Without this cooperative super() call the queued reason is masked by
        # the override and a failed stage can keep tracking its terminal frame
        # forever instead of performing the bounded full-episode rollback.
        pending_reason = super().get_auto_reset_reason()
        if pending_reason is not None:
            return pending_reason

        root_height = float(self.data.qpos[2])
        if root_height < self._fall_reset_min_height:
            return f"root height {root_height:.3f} < {self._fall_reset_min_height:.3f}"

        root_quat_xyzw = np.array(self.data.qpos[3:7][[1, 2, 3, 0]], dtype=np.float64)
        root_rpy = quaternion_to_euler_array(root_quat_xyzw)
        roll = float(root_rpy[0])
        pitch = float(root_rpy[1])
        if abs(roll) > self._fall_reset_max_abs_roll:
            return f"abs(roll) {abs(roll):.3f} > {self._fall_reset_max_abs_roll:.3f}"
        if abs(pitch) > self._fall_reset_max_abs_pitch:
            return f"abs(pitch) {abs(pitch):.3f} > {self._fall_reset_max_abs_pitch:.3f}"

        if self._fall_reset_on_non_foot_ground_contact:
            for (
                body_id,
                body_name,
                _robot_geom_id,
                geom_name,
                _world_geom_id,
                world_geom_name,
            ) in self._get_robot_world_contact_bodies():
                if body_id not in self._allowed_ground_contact_body_ids:
                    return (
                        f"non-foot ground contact: body={body_name}, geom={geom_name}, "
                        f"world_geom={world_geom_name}"
                    )
        return None

    def _clamp_scalar_joint_qpos_for_reset(self) -> None:
        clipped: list[tuple[str, float, float]] = []
        for joint_id in range(int(self.model.njnt)):
            joint_type = int(self.model.jnt_type[joint_id])
            if joint_type not in (
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
            ):
                continue
            if int(self.model.jnt_limited[joint_id]) == 0:
                continue
            qpos_idx = int(self.model.jnt_qposadr[joint_id])
            lower, upper = self.model.jnt_range[joint_id]
            before = float(self.data.qpos[qpos_idx])
            after = float(np.clip(before, float(lower), float(upper)))
            if abs(after - before) > 1e-8:
                joint_name = mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id
                ) or str(joint_id)
                clipped.append((joint_name, before, after))
                self.data.qpos[qpos_idx] = after
        if clipped:
            logger.warning(
                "Clipped reset qpos to joint limits: {}",
                [(name, round(before, 5), round(after, 5)) for name, before, after in clipped[:12]],
            )

    def _reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.model.qpos0.copy()
        self.data.qvel[:] = 0
        self.data.ctrl[:] = 0
        self.data.qpos[:3] = np.array(self.cfg.robot.init_state.pos)
        self.data.qpos[3:7] = np.array(self.cfg.robot.init_state.rot)[[3, 0, 1, 2]]  # XYZW to WXYZ

        self.data.qpos[self.control_qpos_indices] = self.dof_init_pose

        if hasattr(self, "root_init_pos"):
            self.data.qpos[:3] = self.root_init_pos
            self.data.qpos[3:7] = self.root_init_rot[[3, 0, 1, 2]]
            self.data.qvel[:3] = self.root_init_vel
            # MuJoCo free-joint angular velocity is expressed in the body frame.
            root_init_rot = R.from_quat(self.root_init_rot)
            self.data.qvel[3:6] = root_init_rot.apply(self.root_init_ang_vel, inverse=True)
            self.data.qvel[self.control_qvel_indices] = self.dof_init_vel
            self.data.qpos[self.control_qpos_indices] = self.dof_init_pos
            logger.info("init from motion_lib")
        if (
            getattr(self, "extra_control_enabled", False)
            and len(getattr(self, "extra_control_qpos_indices", ())) > 0
        ):
            self.data.qpos[self.extra_control_qpos_indices] = self.extra_control_target_q.copy()
            self.data.qvel[self.extra_control_qvel_indices] = 0.0

        self.cmd = np.array(self.cfg.deploy.defcmd)
        self._clamp_scalar_joint_qpos_for_reset()

        if self.RAND_IMU:
            self.noise_imu.reset()
        root_quat_norm = float(np.linalg.norm(self.data.qpos[3:7]))
        if not np.isfinite(root_quat_norm) or root_quat_norm <= 1e-8:
            raise RuntimeError(
                f"Invalid root quaternion before MuJoCo reset forward: norm={root_quat_norm}"
            )
        self.data.qpos[3:7] = self.data.qpos[3:7] / root_quat_norm
        if not np.isfinite(self.data.qpos).all():
            bad_indices = np.flatnonzero(~np.isfinite(self.data.qpos))[:16].tolist()
            raise RuntimeError(
                f"Non-finite qpos before MuJoCo reset forward at indices {bad_indices}"
            )
        if not np.isfinite(self.data.qvel).all():
            bad_indices = np.flatnonzero(~np.isfinite(self.data.qvel))[:16].tolist()
            raise RuntimeError(
                f"Non-finite qvel before MuJoCo reset forward at indices {bad_indices}"
            )
        mujoco.mj_forward(self.model, self.data)
        logger.debug(
            "MuJoCo reset forward completed: root_pos={}, ncon={}",
            np.round(self.data.qpos[:3], 4).tolist(),
            int(self.data.ncon),
        )

    @staticmethod
    def pd_control(target_q, q, kp, target_dq, dq, kd):
        """Calculates torques from position commands"""
        if MujocoRobot.RAND_NOISE:
            kp, kd = MujocoRobot.mk_rand_noise(np.array([kp, kd]), MujocoRobot.noise_ratio)
        return (target_q - q) * kp + (target_dq - dq) * kd

    def _get_state(self):
        """Extracts physical states from the mujoco data structure"""
        data = self.data
        self.q_raw = data.qpos.astype(np.double)[self.control_qpos_indices]
        self.q = self.q_raw.copy()
        # WXYZ
        # 3 dim base pos + 4 dim quat + 12 dim actuation angles
        self.dq_raw = data.qvel.astype(np.double)[self.control_qvel_indices]
        self.dq = self.dq_raw.copy()
        # 3 dim base vel + 3 dim omega + 12 dim actuation vel

        self.pos = data.qpos.astype(np.double)[:3]
        self.quat_raw = data.qpos.astype(np.double)[3:7][[1, 2, 3, 0]]  # WXYZ to XYZW
        self.quat = self.quat_raw.copy()
        self.vel = data.qvel.astype(np.double)[:3]
        self.omega_raw = data.qvel.astype(np.double)[3:6]
        self.omega = self.omega_raw.copy()

        # Get rigid body positions and rotations directly from MuJoCo
        self.rigid_body_pos = data.xpos.copy()  # Make a copy to avoid reference issues
        rigid_body_rot = data.xquat.copy()  # WXYZ format
        rigid_body_rot_xyzw = rigid_body_rot[:, [1, 2, 3, 0]]

        # Optimize: cache tensor conversions and avoid repeated allocations
        if (
            not hasattr(self, "_rigid_body_pos_tensor")
            or self._rigid_body_pos_tensor.shape[0] != self.rigid_body_pos.shape[0]
        ):
            # Initialize cached tensors only once or when size changes
            self._rigid_body_pos_tensor = torch.zeros_like(
                torch.from_numpy(self.rigid_body_pos)
            ).float()
            self._rigid_body_rot_tensor = torch.zeros_like(
                torch.from_numpy(rigid_body_rot_xyzw)
            ).float()

        # Update cached tensors in-place to avoid memory allocation
        self._rigid_body_pos_tensor.copy_(torch.from_numpy(self.rigid_body_pos))
        self._rigid_body_rot_tensor.copy_(torch.from_numpy(rigid_body_rot_xyzw))

        # Use cached tensors for computation
        parent_pos = self._rigid_body_pos_tensor[self.extend_body_parent_ids]
        parent_rot = self._rigid_body_rot_tensor[self.extend_body_parent_ids]

        rotated_pos_in_parent = my_quat_rotate(parent_rot, self.extend_pos.reshape(-1, 3))
        curr_pos = rotated_pos_in_parent + parent_pos

        # Update rigid_body_pos_extend in-place if possible
        # Use body_names order if available, otherwise use default [1:] indexing
        if self.body_indices is not None:
            # Select body positions according to body_names order
            ordered_body_pos = self._rigid_body_pos_tensor[self.body_indices]
            new_rigid_body_pos_extend = torch.cat([ordered_body_pos, curr_pos], dim=0).unsqueeze(0)
        else:
            # Fallback to original [1:] indexing
            new_rigid_body_pos_extend = torch.cat(
                [self._rigid_body_pos_tensor[1:], curr_pos], dim=0
            ).unsqueeze(0)

        if (
            hasattr(self, "rigid_body_pos_extend")
            and self.rigid_body_pos_extend.shape == new_rigid_body_pos_extend.shape
        ):
            self.rigid_body_pos_extend.copy_(new_rigid_body_pos_extend)
        else:
            self.rigid_body_pos_extend = new_rigid_body_pos_extend

        # print(self.omega_raw)
        if self.RAND_OFFSET:
            self.q = self.q_raw - self._motor_offset

        if self.RAND_IMU:
            step_noise_imu = self.noise_imu.x

            self.rpy = (quaternion_to_euler_array(self.quat)) + step_noise_imu[
                :3
            ] * self.noise_imu_rpy * (np.pi / 180)
            self.quat = rpy_to_quaternion_array(self.rpy)
            quat_dist = np.arccos(np.clip(np.abs(np.dot(self.quat_raw, self.quat)), -1.0, 1.0))

            self.omega = self.omega + step_noise_imu[3:] * self.noise_imu_omega

            # print('quat_dist:', quat_dist)
            # print('rpy', self.rpy)
            # print('omega', self.omega, '\t| omega_raw', self.omega_raw, '\t| step_noise_imu', step_noise_imu[3:])
            # breakpoint()

        if self.RAND_RADIAL:
            # self.omega = self.radial_perturbation(self.omega)
            self.dq = self.radial_perturbation(self.dq)

            # print(f"{self.omega=}, {self.omega_raw=}")
            print(f"{self.dq=}, {self.dq_raw=}")

        r = R.from_quat(self.quat)  # R.from_quat: need xyzw
        self.rpy = quaternion_to_euler_array(self.quat)  # need xyzw
        self.rpy[self.rpy > math.pi] -= 2 * math.pi
        self.gvec = r.apply(np.array([0.0, 0.0, -1.0]), inverse=True).astype(np.double)

    def _refresh_actuator_state(self) -> None:
        """Refresh only state required by the 400 Hz actuator controllers.

        Full body kinematics and task phase machines remain owned by
        ``GetState``. The remaining physics substeps only need fresh joint
        position and velocity for PD torque computation.
        """

        self.q_raw = np.asarray(self.data.qpos[self.control_qpos_indices], dtype=np.float64)
        self.dq_raw = np.asarray(self.data.qvel[self.control_qvel_indices], dtype=np.float64)
        self.q = self.q_raw.copy()
        self.dq = self.dq_raw.copy()
        if self.RAND_OFFSET:
            self.q -= self._motor_offset

    def _sanity_check(self, target_q):
        unsafe_dof = np.where((np.abs(target_q - self.q) > 220) | (np.abs(self.dq) > 600))[0]
        if len(unsafe_dof) > 0:
            for motor_idx in unsafe_dof:
                logger.error(
                    f"Action of joint {motor_idx} is too large.\n"
                    f"target q\t: {target_q[motor_idx]} \n"
                    f"target dq\t: {0} \n"
                    f"q\t\t: {self.q[motor_idx]} \n"
                    f"dq\t\t: {self.dq[motor_idx]}\n"
                )
                # breakpoint()

    def _apply_wrist_reference_pid_override(self, tau: np.ndarray) -> np.ndarray:
        joint_indices = getattr(self, "wrist_reference_pid_joint_indices", None)
        if joint_indices is None or joint_indices.size == 0:
            return tau
        tau_override = self.compute_wrist_reference_pid_tau(
            self.q,
            self.dq,
            step_dt=self.sim_dt,
        )
        if tau_override is None:
            return tau
        joint_indices, tau_override = tau_override
        tau[joint_indices] = tau_override
        return tau

    def _apply_pick_place_joint_pid_override(self, tau: np.ndarray) -> np.ndarray:
        compute_override = getattr(self, "compute_pick_place_joint_pid_tau", None)
        if compute_override is None:
            return tau
        result = compute_override(
            self.q,
            self.dq,
            step_dt=self.sim_dt,
        )
        if result is None:
            return tau
        joint_indices, tau_override = result
        if joint_indices is None or len(joint_indices) == 0:
            return tau
        tau[np.asarray(joint_indices, dtype=np.int32)] = np.asarray(tau_override, dtype=np.float64)
        return tau

    _motor_offset = np.array(
        [3, 0.5, 2, -0.5, -1, 1, -2, 1, -0.3, 1, 0.3, 0.1, 0, 0, 0, 0, 1, 0, -1, -2, 0, 0, 0]
    ) * (np.pi / 180)  # [23]

    def _apply_action(self, target_q):
        self._sanity_check(target_q)

        # logger.info(f"target_q: {target_q}")
        rand_mask = np.random.random(self.num_actions) < self.mask_ratio

        rand_delay = (
            np.random.randint(
                (1e-3 * self.delay_ratio[0]) // self.sim_dt,
                (1e-3 * self.delay_ratio[1]) // self.sim_dt,
            )
            * self.RAND_DELAY
        )
        step_delay = rand_delay // self.decimation
        substep_delay = rand_delay - step_delay * self.decimation

        def _action_to_target_q(action):
            if isinstance(action, torch.Tensor):
                action = action.detach().cpu().numpy()
            else:
                action = np.asarray(action)
            return (
                np.clip(action, -self.clip_action_limit, self.clip_action_limit) * self.action_scale
                + self.dof_init_pose
            )

        if step_delay == 0:
            old_action = self.history_handler.history["actions"][0, step_delay]
            old_trg_q = _action_to_target_q(old_action)
            cur_trg_q = target_q
        else:
            old_action = self.history_handler.history["actions"][0, step_delay]
            cur_action = self.history_handler.history["actions"][0, step_delay + 1]
            old_trg_q = _action_to_target_q(old_action)
            cur_trg_q = _action_to_target_q(cur_action)

        for i in range(self.decimation):
            if i == 0:
                # Preserve the legacy v1 tracker's exact phase-transition
                # point after ApplyAction increments its 50 Hz timer.
                self.GetState()
            else:
                self._refresh_actuator_state()

            if self.RAND_DELAY and i < substep_delay:
                target_q = old_trg_q
            elif self.RAND_MASK:
                target_q = cur_trg_q * rand_mask + old_trg_q * (1 - rand_mask)
            else:
                target_q = cur_trg_q

            # if self.RAND_OFFSET:
            #     target_q = target_q + self._motor_offset

            if self.policy_actuator_mode == "position":
                tau = self.pd_control(
                    target_q,
                    self.q,
                    self.actuator_kp,
                    0,
                    self.dq,
                    self.actuator_kd,
                )
                ctrl_cmd = np.clip(
                    target_q,
                    self.policy_ctrl_range[:, 0],
                    self.policy_ctrl_range[:, 1],
                )
            else:
                tau = self.pd_control(
                    target_q,
                    self.q,
                    self.actuator_kp,
                    0,
                    self.dq,
                    self.actuator_kd,
                )

                if self.TANH_ATTACK:
                    kappa = {
                        4: 15,
                        10: 15,
                        13: 200,
                        # 14:200,
                    }
                    # tau = np.tanh(tau)
                    for i in kappa.keys():
                        tau[i] = np.tanh(tau[i] / kappa[i]) * kappa[i]

                if self.RAND_NOISE:
                    tau = MujocoRobot.mk_rand_noise(tau, MujocoRobot.noise_ratio)
                tau = self._apply_wrist_reference_pid_override(tau)
                tau = self._apply_pick_place_joint_pid_override(tau)
                # print("tau",tau)
                # logger.info(f"tau: {tau}")
                tau = self._limit_policy_motor_torques(tau)
                ctrl_cmd = tau

            # 记录力矩用于可视化
            if self._torque_display_enabled:
                self._td_cur_tau[:] = tau
                np.maximum(self._td_max_tau, np.abs(tau), out=self._td_max_tau)

            # MujocoRobot.print_torque(tau)
            # tau*=0
            # print(np.linalg.norm(target_q-self.q), np.linalg.norm(self.dq), np.linalg.norm(tau))
            # self.data.qpos[:3] = np.array([0,0,1])
            full_ctrl = np.zeros(self.model.nu, dtype=np.float64)
            full_ctrl[self.policy_actuator_ids] = ctrl_cmd

            if getattr(self, "extra_control_enabled", False):
                extra_q = self.data.qpos[self.extra_control_qpos_indices].astype(np.float64)
                extra_dq = self.data.qvel[self.extra_control_qvel_indices].astype(np.float64)
                extra_target_q = self.extra_control_target_q
                max_gripper_target_speed = float(
                    os.environ.get("GROOT_SPATIAL_GRIPPER_MAX_TARGET_SPEED_RAD_S", "0")
                )
                if max_gripper_target_speed > 0.0:
                    applied_target_q = np.asarray(
                        getattr(
                            self,
                            "_extra_control_rate_limited_target_q",
                            extra_q,
                        ),
                        dtype=np.float64,
                    ).copy()
                    # Wrist targets remain synchronized to the motion
                    # reference. Limit only physical finger/thumb targets.
                    gripper_indices = self._extra_control_gripper_indices()
                    applied_target_q[:] = self.extra_control_target_q
                    if gripper_indices.size:
                        previous_gripper_targets = np.asarray(
                            getattr(
                                self,
                                "_extra_control_rate_limited_target_q",
                                extra_q,
                            ),
                            dtype=np.float64,
                        )[gripper_indices]
                        max_target_delta = max_gripper_target_speed * float(self.sim_dt)
                        applied_target_q[gripper_indices] = previous_gripper_targets + np.clip(
                            self.extra_control_target_q[gripper_indices] - previous_gripper_targets,
                            -max_target_delta,
                            max_target_delta,
                        )
                    self._extra_control_rate_limited_target_q = applied_target_q
                    extra_target_q = applied_target_q
                extra_tau = self.pd_control(
                    extra_target_q,
                    extra_q,
                    self.extra_control_kp,
                    0,
                    extra_dq,
                    self.extra_control_kd,
                )
                wrist_extra_override = self.compute_wrist_reference_pid_extra_tau(
                    extra_q,
                    extra_dq,
                    step_dt=self.sim_dt,
                )
                if wrist_extra_override is not None:
                    wrist_extra_indices, wrist_extra_tau = wrist_extra_override
                    extra_tau[np.asarray(wrist_extra_indices, dtype=np.int32)] = np.asarray(
                        wrist_extra_tau,
                        dtype=np.float64,
                    )
                extra_effort_limit = (
                    self.extra_control_closed_effort_limit
                    if self.extra_control_mode == "closed"
                    else (
                        self.extra_control_open_effort_limit
                        if self.extra_control_mode == "open"
                        else self.extra_control_effort_limit
                    )
                )
                hold_force = getattr(self, "_gripper_hold_force", None)
                if hold_force is not None:
                    extra_effort_limit = hold_force.limits(
                        extra_effort_limit,
                        np.asarray(self.extra_control_target_q, dtype=np.float64),
                        dt=float(self.sim_dt),
                    )
                extra_tau = clip_torques_to_actuator_limits(
                    extra_tau,
                    extra_dq,
                    extra_effort_limit,
                    self.extra_control_max_torque_speed,
                    self.extra_control_no_load_speed,
                )
                if hold_force is not None:
                    extra_tau = hold_force.limit_opening_torque(extra_tau)
                full_ctrl[self.extra_control_actuator_ids] = extra_tau

            self.data.ctrl[:] = full_ctrl
            if self.HANG:
                # self.data.ctrl[14] = 0.5
                self.data.qpos[:3] = np.array([0, 0, 1])
                self.data.qpos[3:7] = np.array([1, 0, 0, 0])

            mujoco.mj_step(self.model, self.data)  # type: ignore

            if self.RAND_IMU:
                self.noise_imu.step()

            self.tracking()
        motion_times = torch.tensor((self.timer + 1) * self.dt, dtype=torch.float32)
        hold_after_motion_end = False
        if hasattr(self, "_should_hold_after_motion_end"):
            hold_after_motion_end = bool(self._should_hold_after_motion_end())
        if (
            motion_times > self.motion_length
            and not hold_after_motion_end
            and not getattr(self, "_force_stand_reference", False)
            and not getattr(self, "_pick_place_sequence_enabled", False)
        ):
            need_next_task = True
        else:
            need_next_task = False
        self.render_step(need_next_task=need_next_task)
        # self._subtimer += 1

    # Noise Version ApplyAction & Obs
    def ApplyAction(self, action):
        if self.RAND_NOISE:
            action = MujocoRobot.mk_rand_noise(action, MujocoRobot.noise_ratio)
        URCIRobot.ApplyAction(self, action)
        state = getattr(self, "_pick_place_sequence", None)
        self._capture_replay_step(
            stage=str(state.get("stage", "")) if isinstance(state, dict) else "",
            has_object=bool(state.get("has_object", False)) if isinstance(state, dict) else False,
            segment_attempt=(
                int(state.get("segment_attempt", 0)) if isinstance(state, dict) else 0
            ),
        )

    def _capture_replay_step(
        self, *, stage: str, has_object: bool, segment_attempt: int = 0
    ) -> None:
        recorder = getattr(self, "_replay_recorder", None)
        if recorder is None or not recorder.enabled:
            return
        interactive_state = getattr(self, "_interactive_task_sequence", None)
        if isinstance(interactive_state, dict):
            segment_index = int(interactive_state.get("segment_index", 0))
            phase_index = interactive_state.get("phase_index")
            if bool(interactive_state.get("finalizing", False)):
                stage = "final_default_pose_return"
            elif phase_index is None:
                stage = f"segment_{segment_index:02d}_sonic"
            else:
                try:
                    segment = interactive_state["plan"]["segments"][segment_index]
                    phase = segment["ik_plan"]["phases"][int(phase_index)]
                    phase_type = str(phase.get("phase_type", "ik"))
                except (KeyError, IndexError, TypeError, ValueError):
                    phase_type = "ik"
                stage = f"segment_{segment_index:02d}_phase_{int(phase_index):02d}_{phase_type}"
        reference_qpos = self.get_reference_motion_qpos_for_visualization()
        display_reference_time_s = getattr(self, "_policy_current_reference_time_s", float("nan"))
        if (
            isinstance(interactive_state, dict)
            and not getattr(self, "_motion_warmup_active", False)
            and not getattr(self, "_force_stand_reference", False)
            and getattr(self, "_frozen_reference_motion", None) is None
        ):
            # ApplyAction has just advanced physics by one control interval.
            # The cached observation ref belongs to the interval start. Sample
            # the active MotionLib at the endpoint for same-time actual/ref RGB.
            display_reference_time_s = self._current_motion_reference_time_s()
            reference_qpos = self.get_motion_lib_qpos_for_visualization_at_time(
                self.motion_lib, self.motion_ids, display_reference_time_s
            )
        recorder.capture(
            control_step=int(getattr(self, "timer", 0)),
            reference_phase=float(getattr(self, "ref_motion_phase", 0.0)),
            stage=stage,
            has_object=has_object,
            segment_attempt=segment_attempt,
            reference_qpos=reference_qpos,
            reference_timing=(
                display_reference_time_s,
                getattr(self, "_policy_current_reference_time_s", float("nan")),
                getattr(self, "_policy_reference_time_s", float("nan")),
                getattr(self, "_policy_observation_sim_time_s", float("nan")),
            ),
        )

    def _infer_replay_success(self) -> bool | None:
        completion = getattr(self, "_gripper_schedule_completion_last_result", None)
        if isinstance(completion, dict):
            checks = completion.get("checks")
            if isinstance(checks, dict) and checks:
                return bool(all(bool(value) for value in checks.values()))
        state = getattr(self, "_pick_place_sequence", None)
        if isinstance(state, dict):
            if str(state.get("stage", "")) in {"roundtrip_done", "done"}:
                return True
            if str(state.get("stage", "")) == "pick_test_done":
                achieved_lift = float(state.get("pick_test_lift_achieved_m", 0.0))
                required_lift = float(state.get("pick_test_min_object_lift_m", 0.0))
                return bool(state.get("has_object", False) and achieved_lift >= required_lift)
            if state.get("last_reset_reason"):
                return False
        return None

    def finalize_replay_capture(
        self,
        *,
        success: bool | None = None,
        reason: str = "runtime_exit",
    ) -> Path | None:
        recorder = getattr(self, "_replay_recorder", None)
        if recorder is None or not recorder.enabled:
            return None
        already_finalized = recorder.finalized
        if success is None:
            success = self._infer_replay_success()
        metadata_provider = getattr(self, "_segment_recovery_replay_metadata", None)
        if callable(metadata_provider):
            segment_metadata = metadata_provider()
            if segment_metadata:
                recorder.set_metadata_extension("segment_recovery", segment_metadata)
        contract_provider = getattr(self, "_motion_tracking_contract_replay_metadata", None)
        if callable(contract_provider):
            recorder.set_metadata_extension("pure_motion_tracking_contract", contract_provider())
        holding_force = getattr(self, "_gripper_hold_force", None)
        if holding_force is not None:
            recorder.set_metadata_extension("gripper_holding_effort", holding_force.metadata())
        artifacts = recorder.finalize(success=success, reason=reason)
        ego_renderer = getattr(self, "_groot_spatial_ego_renderer", None)
        if ego_renderer is not None:
            try:
                ego_renderer.close()
            except Exception as exc:
                logger.warning("Failed to close GR00T ego renderer cleanly: {}", exc)
            finally:
                self._groot_spatial_ego_renderer = None
        if artifacts is None:
            return None
        if not already_finalized:
            logger.info(
                "G1 replay data saved: trajectory={}, model={}, frames={}, success={}",
                artifacts.trajectory_path,
                artifacts.model_path,
                artifacts.frame_count,
                success,
            )
        return artifacts.trajectory_path

        # breakpoint()

    # def Obs(self):

    #     # return {k: torch2np(v) for k, v in self.obs_buf_dict.items()}

    #     actor_obs = torch2np(self.obs_buf_dict['actor_obs']).reshape(1, -1)
    #     if self.RAND_NOISE:
    #         actor_obs = MujocoRobot.mk_rand_noise(actor_obs, MujocoRobot.noise_ratio)
    #     return {
    #         'actor_obs': actor_obs
    #         }

    def _get_motion_to_save_torch(self) -> Tuple[float, Dict[str, torch.Tensor]]:
        from scipy.spatial.transform import Rotation as sRot

        motion_time = (self.timer) * self.dt

        root_trans = self.pos
        root_rot = self.quat  # XYZW
        root_rot_vec = torch.from_numpy(sRot.from_quat(root_rot).as_rotvec()).float()  # type: ignore
        dof = self.q
        # T, num_env, J, 3
        # print(self._motion_lib.mesh_parsers.dof_axis)
        pose_aa = torch.cat(
            [
                root_rot_vec[..., None, :],
                torch.from_numpy(self._dof_axis * dof[..., None]),
                torch.zeros((self.num_augment_joint, 3)),
            ],
            axis=0,
        )  # type: ignore

        return motion_time, {
            "root_trans_offset": torch.from_numpy(root_trans),
            "root_rot": torch.from_numpy(root_rot),  # 统一save xyzw
            "dof": torch.from_numpy(dof),
            "pose_aa": pose_aa,
            "action": torch.from_numpy(self.act),
            # 'actor_obs': np2torch(self.obs_buf_dict['actor_obs']),
            "terminate": torch.zeros((1,)),
            "dof_vel": torch.from_numpy(self.dq),
            "root_lin_vel": torch.from_numpy(self.vel),
            "root_ang_vel": torch.from_numpy(self.omega),
            "clock_time": torch.from_numpy(np.array([time.time()])),
            "tau": torch.from_numpy(self.data.ctrl).clone(),
            "cmd": torch.from_numpy(self.cmd),
            "root_rot_raw": torch.from_numpy(self.quat_raw),
            "root_ang_vel_raw": torch.from_numpy(self.omega_raw),
        }

    def _get_motion_to_save_np(self) -> Tuple[float, Dict[str, np.ndarray]]:
        from scipy.spatial.transform import Rotation as sRot

        motion_time = (self.timer) * self.dt

        root_trans = self.pos
        root_rot = self.quat  # XYZW
        root_rot_vec = np.array(sRot.from_quat(root_rot).as_rotvec(), dtype=np.float32)  # type: ignore
        dof = self.q
        # T, num_env, J, 3
        # print(self._motion_lib.mesh_parsers.dof_axis)
        pose_aa = np.concatenate(
            [
                root_rot_vec[..., None, :],
                np.array(self._dof_axis * dof[..., None]),
                np.zeros((self.num_augment_joint, 3)),
            ],
            axis=0,
        )  # type: ignore

        return motion_time, {
            "root_trans_offset": (root_trans).copy(),
            "root_rot": (root_rot).copy(),  # 统一save xyzw
            "dof": (dof).copy(),
            "pose_aa": pose_aa,
            "action": (self.act).copy(),
            # 'actor_obs': (self.obs_buf_dict['actor_obs']),
            "terminate": np.zeros((1,)),
            "dof_vel": (self.dq).copy(),
            "root_lin_vel": (self.vel).copy(),
            "root_ang_vel": (self.omega).copy(),
            "clock_time": (np.array([time.time()])),
            "tau": (self.data.ctrl).copy(),
            "cmd": (self.cmd).copy(),
        }

    _get_motion_to_save = _get_motion_to_save_np

    def tracking(self):
        # breakpoint()
        # print(np.linalg.norm(self.data.xpos[6]-self.data.xpos[12]))
        pedal_pair = getattr(self, "_task10_pedal_contact_geom_ids", None)
        pedal_diagnostics = getattr(self, "_task10_pedal_contact_diagnostics", None)
        if pedal_pair is not None and pedal_diagnostics is not None:
            joint_qpos_indices = getattr(
                self,
                "_task10_pedal_contact_joint_qpos_indices",
                None,
            )
            if joint_qpos_indices is not None:
                (
                    pedal_qpos_index,
                    lid_qpos_index,
                    pedal_press_sign,
                    pedal_press_scale,
                    lid_open_sign,
                ) = joint_qpos_indices
                pedal_diagnostics["max_pedal_press_m"] = max(
                    float(pedal_diagnostics["max_pedal_press_m"]),
                    max(
                        0.0,
                        float(pedal_press_sign)
                        * float(self.data.qpos[pedal_qpos_index])
                        * float(pedal_press_scale),
                    ),
                )
                pedal_diagnostics["max_lid_angle_rad"] = max(
                    float(pedal_diagnostics["max_lid_angle_rad"]),
                    max(
                        0.0,
                        float(lid_open_sign) * float(self.data.qpos[lid_qpos_index]),
                    ),
                )
            sole_geom_id, pedal_geom_ids = pedal_pair
            pedal_geom_ids = set(pedal_geom_ids)
            pair_contacts = []
            for contact_index in range(int(self.data.ncon)):
                contact = self.data.contact[contact_index]
                contact_geom_ids = {int(contact.geom1), int(contact.geom2)}
                if sole_geom_id in contact_geom_ids and bool(
                    contact_geom_ids.intersection(pedal_geom_ids)
                ):
                    pair_contacts.append((contact_index, contact))
            if pair_contacts:
                control_step = int(getattr(self, "_recording_control_steps", 0))
                pedal_diagnostics["contact_steps"] += 1
                if pedal_diagnostics["first_control_step"] is None:
                    pedal_diagnostics["first_control_step"] = control_step
                pedal_diagnostics["last_control_step"] = control_step
                pedal_diagnostics["max_simultaneous_contacts"] = max(
                    int(pedal_diagnostics["max_simultaneous_contacts"]),
                    len(pair_contacts),
                )
                pedal_diagnostics["max_penetration_m"] = max(
                    float(pedal_diagnostics["max_penetration_m"]),
                    max(max(0.0, -float(contact.dist)) for _, contact in pair_contacts),
                )
                contact_force = np.zeros(6, dtype=np.float64)
                for contact_index, _ in pair_contacts:
                    mujoco.mj_contactForce(
                        self.model,
                        self.data,
                        contact_index,
                        contact_force,
                    )
                    pedal_diagnostics["max_normal_force_n"] = max(
                        float(pedal_diagnostics["max_normal_force_n"]),
                        abs(float(contact_force[0])),
                    )
                    contact = self.data.contact[contact_index]
                    normal_z = abs(float(contact.frame[2]))
                    pedal_diagnostics["max_abs_contact_normal_z"] = max(
                        float(pedal_diagnostics["max_abs_contact_normal_z"]),
                        normal_z,
                    )
                    pedal_diagnostics["max_abs_vertical_normal_force_n"] = max(
                        float(pedal_diagnostics["max_abs_vertical_normal_force_n"]),
                        abs(float(contact_force[0])) * normal_z,
                    )
                    contact_z = float(contact.pos[2])
                    current_min_z = pedal_diagnostics["min_contact_z_m"]
                    current_max_z = pedal_diagnostics["max_contact_z_m"]
                    pedal_diagnostics["min_contact_z_m"] = (
                        contact_z if current_min_z is None else min(float(current_min_z), contact_z)
                    )
                    pedal_diagnostics["max_contact_z_m"] = (
                        contact_z if current_max_z is None else max(float(current_max_z), contact_z)
                    )
        if not getattr(self, "_log_contacts", False):
            return
        if self.data.ncon > 0 and np.any(self.data.contact.pos[:, 2] > 0.01):
            names_list = self.model.names.decode("utf-8").split("\x00")
            res = np.zeros((6, 1), dtype=np.float64)

            def get_geom_name(geom_id):
                try:
                    body_id = self.model.geom_bodyid[geom_id]
                    if body_id + 1 < len(names_list):
                        return names_list[body_id + 1]
                    else:
                        return f"geom_{geom_id}"
                except IndexError:
                    return f"unknown_geom_{geom_id}"

            geom_force = lambda x: mujoco.mj_contactForce(self.model, self.data, x, res)  # type:ignore

            for contact in self.data.contact[: self.data.ncon]:
                if contact.pos[2] > 0.01 and contact.geom1 != 0 and contact.geom2 != 0:
                    geom1_name = get_geom_name(contact.geom1)
                    geom2_name = get_geom_name(contact.geom2)
                    logger.warning(
                        f"Warning!!! Collision between '{geom1_name, contact.geom1}' and '{geom2_name, contact.geom2}' at position {contact.pos}."
                    )
                    # breakpoint()

    def _make_buffer(self):
        super()._make_buffer()

    def next_task(self):
        self.motion_start_idx += 1
        logger.info(f"DEBUG: motion_start_idx = {self.motion_start_idx}")

        # Get num_motions from motion_lib
        if hasattr(self, "motion_lib") and self.motion_lib is not None:
            num_motions = self.motion_lib._num_unique_motions
            logger.info(f"DEBUG: num_motions = {num_motions}")
            # self.save_batch()
            if self.motion_start_idx >= num_motions:
                self.motion_start_idx = 0
            # self.motion_lib.load_motions(random_sample=False, start_idx=self.motion_start_idx)
            self.motion_ids = self.motion_lib.sample_motions(
                n=1, start_idx=self.motion_start_idx, random_sample=False
            )
            self._update_init_state()
            self.Reset()
        else:
            logger.warning("No motion_lib available, cannot switch to next task")
