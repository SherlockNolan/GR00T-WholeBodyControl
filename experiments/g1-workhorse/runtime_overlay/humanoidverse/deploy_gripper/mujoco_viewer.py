"""MuJoCo viewer, capture, and debug visualization plugins."""

from humanoidverse.deploy_gripper.mujoco_common import *  # noqa: F401,F403


class MViewerPlugin:
    # TODO: visualize the motion keypoint in MujocoViewer
    is_pause = False
    fps = 25
    macro_block_size = 16

    def _get_front_camera_pose(self) -> tuple[np.ndarray, float, float, float]:
        lookat = np.array([1.24, 0.18, 1.00], dtype=np.float64)
        distance = 2.15
        azimuth = 152.0
        elevation = -13.0

        scene_metadata_path = OmegaConf.select(
            self.cfg, "deploy.grasp_scene.scene_metadata", default=None
        )
        if scene_metadata_path:
            metadata_path = Path(scene_metadata_path)
            if not metadata_path.is_absolute():
                metadata_path = Path.cwd() / metadata_path
            if metadata_path.exists():
                try:
                    metadata = json.loads(metadata_path.read_text())
                    root_pos = np.asarray(
                        metadata.get("robot_state", {})
                        .get("root", {})
                        .get("position", [0.0, 0.0, 0.83]),
                        dtype=np.float64,
                    )
                    tables = metadata.get("tables", [])
                    table_positions = [
                        np.asarray(table.get("position", [1.0, 0.0, 0.38]), dtype=np.float64)
                        for table in tables
                    ]
                    objects = metadata.get("scene_graph", {}).get("objects", [])
                    object_positions = [
                        np.asarray(
                            obj.get("pose", {}).get("position", [1.18, -0.18, 0.89]),
                            dtype=np.float64,
                        )
                        for obj in objects
                        if obj.get("type") != "placement_target"
                    ]
                    anchor_points = [root_pos] + table_positions + object_positions
                    if anchor_points:
                        stacked = np.stack(anchor_points, axis=0)
                        lookat = stacked.mean(axis=0)
                        lookat[2] = max(
                            float(root_pos[2] + 0.14), float(np.max(stacked[:, 2]) + 0.08)
                        )
                        planar_span = np.max(stacked[:, :2], axis=0) - np.min(
                            stacked[:, :2], axis=0
                        )
                        distance = float(
                            np.clip(1.8 + 0.65 * np.linalg.norm(planar_span), 1.9, 2.7)
                        )
                except Exception as exc:
                    logger.warning(
                        f"Failed to derive camera pose from scene metadata {metadata_path}: {exc}"
                    )

        grasp_focus_target = (
            self._resolve_grasp_pose_visual_target()
            if hasattr(self, "_resolve_grasp_pose_visual_target")
            else None
        )
        if grasp_focus_target is not None:
            focus_points = []
            pregrasp_pos = grasp_focus_target.get("pregrasp_world_position")
            grasp_pos = grasp_focus_target.get("grasp_world_position")
            if pregrasp_pos is not None:
                focus_points.append(np.asarray(pregrasp_pos, dtype=np.float64))
            if grasp_pos is not None:
                focus_points.append(np.asarray(grasp_pos, dtype=np.float64))
            if focus_points:
                focus_stack = np.stack(focus_points, axis=0)
                focus_center = focus_stack.mean(axis=0)
                lookat = np.array(
                    [
                        float(focus_center[0] - 0.02),
                        float(focus_center[1] + 0.01),
                        float(focus_center[2] + 0.06),
                    ],
                    dtype=np.float64,
                )
                distance = min(distance, 1.82)
                elevation = -11.0

        lookat = np.array(
            [
                float(OmegaConf.select(self.cfg, "deploy.camera.lookat_x", default=lookat[0])),
                float(OmegaConf.select(self.cfg, "deploy.camera.lookat_y", default=lookat[1])),
                float(OmegaConf.select(self.cfg, "deploy.camera.lookat_z", default=lookat[2])),
            ],
            dtype=np.float64,
        )
        distance = float(OmegaConf.select(self.cfg, "deploy.camera.distance", default=distance))
        azimuth = float(OmegaConf.select(self.cfg, "deploy.camera.azimuth", default=azimuth))
        elevation = float(OmegaConf.select(self.cfg, "deploy.camera.elevation", default=elevation))
        return lookat, distance, azimuth, elevation

    def _apply_front_camera(self, camera):
        if bool(getattr(self, "_web_pick_video_visuals_enabled", False)):
            lookat, distance, azimuth, elevation = self._get_web_pick_video_camera_pose()
        else:
            lookat, distance, azimuth, elevation = self._get_front_camera_pose()
        camera.lookat[:] = lookat
        camera.distance = distance
        camera.azimuth = azimuth
        camera.elevation = elevation

    def _update_dynamic_camera(self, camera):
        if camera is None or not hasattr(self, "pos"):
            return
        dynamic_camera = OmegaConf.select(self.cfg, "deploy.camera.dynamic", default=True)
        if isinstance(dynamic_camera, str):
            dynamic_camera = dynamic_camera.strip().lower() in {"1", "true", "yes", "on"}
        if not bool(dynamic_camera):
            self._apply_front_camera(camera)
            return
        if bool(getattr(self, "_web_pick_video_visuals_enabled", False)):
            lookat, distance, azimuth, elevation = self._get_web_pick_video_camera_pose()
            camera.lookat[:] = lookat
            camera.distance = distance
            camera.azimuth = azimuth
            camera.elevation = elevation
            return
        base_lookat, distance, azimuth, elevation = self._get_front_camera_pose()
        lookat = np.asarray(base_lookat, dtype=np.float64).copy()
        target = self._resolve_grasp_pose_visual_target()
        if target is not None:
            focus_points = []
            for key in ("pregrasp_world_position", "grasp_world_position"):
                point = target.get(key)
                if point is not None:
                    point_np = np.asarray(point, dtype=np.float64)
                    if point_np.shape == (3,) and np.all(np.isfinite(point_np)):
                        focus_points.append(point_np)
            if focus_points:
                focus_center = np.stack(focus_points, axis=0).mean(axis=0)
                lookat = 0.88 * lookat + 0.12 * focus_center
                lookat[2] = max(float(lookat[2]), float(focus_center[2] + 0.05))
                distance = min(distance, 1.78)
        lookat[0] = 0.90 * lookat[0] + 0.10 * float(self.pos[0] + 1.00)
        lookat[1] = 0.90 * lookat[1] + 0.10 * float(self.pos[1] + 0.28)
        camera.lookat[:] = lookat
        camera.distance = distance
        camera.azimuth = azimuth
        camera.elevation = elevation

    def _get_web_pick_video_focus_points(self) -> list[np.ndarray]:
        points: list[np.ndarray] = []
        root_pos = None
        if hasattr(self, "data") and hasattr(self.data, "qpos") and len(self.data.qpos) >= 3:
            root_pos = np.asarray(self.data.qpos[:3], dtype=np.float64)
        elif hasattr(self, "pos"):
            root_pos = np.asarray(self.pos, dtype=np.float64)
        if root_pos is not None and root_pos.shape == (3,) and np.all(np.isfinite(root_pos)):
            points.append(root_pos)

        state = getattr(self, "_pick_place_sequence", None)
        pick_target = state.get("pick_grasp_target") if isinstance(state, dict) else None
        if isinstance(pick_target, dict):
            for key in ("grasp_world_position", "pregrasp_world_position"):
                point = pick_target.get(key)
                if point is None:
                    continue
                point_np = np.asarray(point, dtype=np.float64)
                if point_np.shape == (3,) and np.all(np.isfinite(point_np)):
                    points.append(point_np)

        if len(points) <= 1:
            scene_metadata_path = OmegaConf.select(
                self.cfg, "deploy.grasp_scene.scene_metadata", default=None
            )
            if scene_metadata_path:
                metadata_path = Path(scene_metadata_path)
                if not metadata_path.is_absolute():
                    metadata_path = Path.cwd() / metadata_path
                if metadata_path.exists():
                    try:
                        metadata = json.loads(metadata_path.read_text())
                        for obj in metadata.get("scene_graph", {}).get("objects", []):
                            if obj.get("type") == "placement_target":
                                continue
                            point_np = np.asarray(
                                obj.get("pose", {}).get("position", [1.0, 0.0, 0.55]),
                                dtype=np.float64,
                            )
                            if point_np.shape == (3,) and np.all(np.isfinite(point_np)):
                                points.append(point_np)
                                break
                    except Exception as exc:
                        logger.warning(
                            f"Failed to read web pick video focus from {metadata_path}: {exc}"
                        )
        return points

    def _get_web_pick_video_camera_pose(self) -> tuple[np.ndarray, float, float, float]:
        focus_points = self._get_web_pick_video_focus_points()
        root_pos = (
            focus_points[0]
            if focus_points
            else np.asarray(getattr(self, "pos", [0.0, 0.0, 0.8]), dtype=np.float64)
        )
        target_pos = (
            focus_points[-1]
            if len(focus_points) >= 2
            else root_pos + np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
        )
        root_xy = np.asarray(root_pos[:2], dtype=np.float64)
        target_xy = np.asarray(target_pos[:2], dtype=np.float64)
        forward_xy = target_xy - root_xy
        forward_norm = float(np.linalg.norm(forward_xy))
        if forward_norm <= 1e-6:
            if hasattr(self, "data") and hasattr(self.data, "qpos") and len(self.data.qpos) >= 7:
                quat_wxyz = np.asarray(self.data.qpos[3:7], dtype=np.float64)
                quat_norm = float(np.linalg.norm(quat_wxyz))
                if quat_norm > 1e-8:
                    yaw = R.from_quat(quat_wxyz[[1, 2, 3, 0]] / quat_norm).as_euler("xyz")[2]
                    forward_xy = np.asarray([np.cos(yaw), np.sin(yaw)], dtype=np.float64)
                else:
                    forward_xy = np.asarray([1.0, 0.0], dtype=np.float64)
            else:
                forward_xy = np.asarray([1.0, 0.0], dtype=np.float64)
        else:
            forward_xy = forward_xy / forward_norm

        scene_center = root_xy + 0.48 * forward_xy
        if len(focus_points) >= 2:
            scene_center = 0.62 * root_xy + 0.38 * target_xy
        lookat_z = float(np.clip(0.78 * float(root_pos[2]) + 0.08, 0.68, 0.82))
        lookat = np.asarray([scene_center[0], scene_center[1], lookat_z], dtype=np.float64)

        azimuth = 152.0
        planar_span = float(np.linalg.norm(target_xy - root_xy)) if len(focus_points) >= 2 else 1.0
        distance = float(np.clip(2.30 + 0.45 * planar_span, 2.45, 3.10))
        elevation = -20.0

        lookat = np.array(
            [
                float(
                    OmegaConf.select(
                        self.cfg, "deploy.web_pick_video.camera.lookat_x", default=lookat[0]
                    )
                ),
                float(
                    OmegaConf.select(
                        self.cfg, "deploy.web_pick_video.camera.lookat_y", default=lookat[1]
                    )
                ),
                float(
                    OmegaConf.select(
                        self.cfg, "deploy.web_pick_video.camera.lookat_z", default=lookat[2]
                    )
                ),
            ],
            dtype=np.float64,
        )
        distance = float(
            OmegaConf.select(self.cfg, "deploy.web_pick_video.camera.distance", default=distance)
        )
        azimuth = float(
            OmegaConf.select(self.cfg, "deploy.web_pick_video.camera.azimuth", default=azimuth)
        )
        elevation = float(
            OmegaConf.select(self.cfg, "deploy.web_pick_video.camera.elevation", default=elevation)
        )
        return lookat, distance, azimuth, elevation

    def _motion_ref_visualization_enabled(self) -> bool:
        return bool(OmegaConf.select(self.cfg, "deploy.motion_ref.enabled", default=True))

    def _grasp_pose_visualization_enabled(self) -> bool:
        return bool(OmegaConf.select(self.cfg, "deploy.grasp_pose_visual.enabled", default=True))

    def _resolve_grasp_pose_visual_target(self):
        if not self._grasp_pose_visualization_enabled():
            return None
        if not hasattr(self, "get_reference_override_target"):
            return None

        target_object_name = OmegaConf.select(
            self.cfg,
            "deploy.grasp_pose_visual.target_object_name",
            default=None,
        )
        if not target_object_name:
            target_object_name = OmegaConf.select(
                self.cfg,
                "deploy.pick_place_sequence.target_object_name",
                default=None,
            )
        if not target_object_name:
            return None

        return self.get_reference_override_target(
            {
                "target_object_name": str(target_object_name),
                "gripper_side": str(
                    OmegaConf.select(
                        self.cfg,
                        "deploy.pick_place_sequence.gripper_side",
                        default="right",
                    )
                ),
                "use_live_object_pose": bool(
                    OmegaConf.select(
                        self.cfg, "deploy.grasp_pose_visual.use_live_object_pose", default=True
                    )
                ),
            }
        )

    def _append_grasp_pose_visuals(self, scene):
        target = self._resolve_grasp_pose_visual_target()
        if target is None:
            return

        grasp_pos = np.asarray(target.get("grasp_world_position"), dtype=np.float64)
        if grasp_pos.shape != (3,) or not np.all(np.isfinite(grasp_pos)):
            return

        axis_len = float(
            OmegaConf.select(self.cfg, "deploy.grasp_pose_visual.axis_length", default=0.13)
        )
        axis_radius = float(
            OmegaConf.select(self.cfg, "deploy.grasp_pose_visual.axis_radius", default=0.008)
        )
        point_radius = float(
            OmegaConf.select(self.cfg, "deploy.grasp_pose_visual.point_radius", default=0.025)
        )
        pregrasp_radius = float(
            OmegaConf.select(self.cfg, "deploy.grasp_pose_visual.pregrasp_radius", default=0.014)
        )
        line_radius = float(
            OmegaConf.select(self.cfg, "deploy.grasp_pose_visual.line_radius", default=0.004)
        )
        point_rgba = _normalize_marker_rgba(
            OmegaConf.select(
                self.cfg, "deploy.grasp_pose_visual.point_rgba", default=[1.0, 0.05, 0.85, 0.95]
            ),
            [1.0, 0.05, 0.85, 0.95],
        )
        pregrasp_rgba = _normalize_marker_rgba(
            OmegaConf.select(
                self.cfg, "deploy.grasp_pose_visual.pregrasp_rgba", default=[1.0, 0.85, 0.05, 0.80]
            ),
            [1.0, 0.85, 0.05, 0.80],
        )
        approach_rgba = _normalize_marker_rgba(
            OmegaConf.select(
                self.cfg, "deploy.grasp_pose_visual.approach_rgba", default=[1.0, 0.85, 0.05, 0.45]
            ),
            [1.0, 0.85, 0.05, 0.45],
        )
        axis_rgba = (
            _normalize_marker_rgba([1.0, 0.05, 0.05, 0.95], [1.0, 0.05, 0.05, 0.95]),
            _normalize_marker_rgba([0.05, 0.85, 0.05, 0.95], [0.05, 0.85, 0.05, 0.95]),
            _normalize_marker_rgba([0.05, 0.35, 1.0, 0.95], [0.05, 0.35, 1.0, 0.95]),
        )
        virtual_gripper_enabled = bool(
            OmegaConf.select(
                self.cfg, "deploy.grasp_pose_visual.virtual_gripper.enabled", default=True
            )
        )
        virtual_gripper_rgba = _normalize_marker_rgba(
            OmegaConf.select(
                self.cfg,
                "deploy.grasp_pose_visual.virtual_gripper.rgba",
                default=[0.05, 0.72, 1.00, 0.48],
            ),
            [0.05, 0.72, 1.00, 0.48],
        )
        virtual_pregrasp_rgba = _normalize_marker_rgba(
            OmegaConf.select(
                self.cfg,
                "deploy.grasp_pose_visual.virtual_gripper.pregrasp_rgba",
                default=[1.00, 0.56, 0.06, 0.42],
            ),
            [1.00, 0.56, 0.06, 0.42],
        )
        virtual_highlight_rgba = _normalize_marker_rgba(
            OmegaConf.select(
                self.cfg,
                "deploy.grasp_pose_visual.virtual_gripper.highlight_rgba",
                default=[1.00, 1.00, 1.00, 0.98],
            ),
            [1.00, 1.00, 1.00, 0.98],
        )
        virtual_pregrasp_highlight_rgba = _normalize_marker_rgba(
            OmegaConf.select(
                self.cfg,
                "deploy.grasp_pose_visual.virtual_gripper.pregrasp_highlight_rgba",
                default=[1.00, 0.98, 0.72, 0.95],
            ),
            [1.00, 0.98, 0.72, 0.95],
        )

        required_geoms = 4
        if target.get("pregrasp_world_position") is not None:
            required_geoms += 2
        if virtual_gripper_enabled:
            required_geoms += 6
            if target.get("pregrasp_world_position") is not None:
                required_geoms += 6
        if scene.maxgeom - scene.ngeom < required_geoms and not getattr(
            self, "_grasp_pose_geom_capacity_warned", False
        ):
            logger.warning(
                f"Grasp pose visualization truncated: need {required_geoms} extra geoms, "
                f"scene has capacity for only {scene.maxgeom - scene.ngeom}."
            )
            self._grasp_pose_geom_capacity_warned = True

        if not add_visual_sphere(scene, grasp_pos, point_radius, point_rgba):
            return

        center_quat_wxyz = target.get(
            "grasp_center_world_quaternion_wxyz", target.get("grasp_world_quaternion_wxyz")
        )
        display_quat_wxyz = target.get(
            "authored_grasp_world_quaternion_wxyz", target.get("grasp_world_quaternion_wxyz")
        )
        if center_quat_wxyz is not None:
            rotation = np.asarray(quat_wxyz_to_matrix(center_quat_wxyz), dtype=np.float64)
            for axis_index in range(3):
                axis_end = grasp_pos + axis_len * rotation[:, axis_index]
                if not add_visual_capsule(
                    scene, grasp_pos, axis_end, axis_radius, axis_rgba[axis_index]
                ):
                    return
            if virtual_gripper_enabled and display_quat_wxyz is not None:
                self._append_virtual_gripper_visual(
                    scene,
                    center_pos=grasp_pos,
                    quat_wxyz=display_quat_wxyz,
                    pregrasp_pos=target.get("pregrasp_world_position"),
                    object_pos=target.get("object_world_position"),
                    rgba=virtual_gripper_rgba,
                    highlight_rgba=virtual_highlight_rgba,
                )

        pregrasp_pos = target.get("pregrasp_world_position")
        if pregrasp_pos is not None:
            pregrasp_pos = np.asarray(pregrasp_pos, dtype=np.float64)
            if pregrasp_pos.shape == (3,) and np.all(np.isfinite(pregrasp_pos)):
                if not add_visual_sphere(scene, pregrasp_pos, pregrasp_radius, pregrasp_rgba):
                    return
                add_visual_capsule(scene, pregrasp_pos, grasp_pos, line_radius, approach_rgba)
                if display_quat_wxyz is not None and virtual_gripper_enabled:
                    self._append_virtual_gripper_visual(
                        scene,
                        center_pos=pregrasp_pos,
                        quat_wxyz=display_quat_wxyz,
                        pregrasp_pos=target.get("pregrasp_world_position"),
                        object_pos=target.get("object_world_position"),
                        rgba=virtual_pregrasp_rgba,
                        highlight_rgba=virtual_pregrasp_highlight_rgba,
                    )

    def _resolve_virtual_gripper_rotation(
        self, center_pos, quat_wxyz, pregrasp_pos=None, object_pos=None
    ):
        del center_pos, pregrasp_pos, object_pos
        grasp_rotation = np.asarray(quat_wxyz_to_matrix(quat_wxyz), dtype=np.float64)
        # The authored scene grasp quaternions use the gripper opening axis on
        # local +X while the virtual box gripper was originally modeled with
        # its jaw separation on local +Y. The virtual gripper should follow the
        # same handedness as the physical robot gripper at the pinch center:
        # +X upward, +Y along the jaw-separation axis, +Z forward/approach.
        virtual_gripper_local_correction = np.array(
            [
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return grasp_rotation @ virtual_gripper_local_correction

    def _append_virtual_gripper_visual(
        self,
        scene,
        *,
        center_pos,
        quat_wxyz,
        pregrasp_pos,
        object_pos,
        rgba,
        highlight_rgba,
    ):
        rotation = self._resolve_virtual_gripper_rotation(
            center_pos, quat_wxyz, pregrasp_pos, object_pos
        )
        if rotation is None:
            return

        center_pos = np.asarray(center_pos, dtype=np.float64)
        finger_half_extents = np.asarray(
            OmegaConf.select(
                self.cfg,
                "deploy.grasp_pose_visual.virtual_gripper.finger_half_extents",
                default=[0.012, 0.005, 0.034],
            ),
            dtype=np.float64,
        )
        bridge_half_extents = np.asarray(
            OmegaConf.select(
                self.cfg,
                "deploy.grasp_pose_visual.virtual_gripper.bridge_half_extents",
                default=[0.018, 0.034, 0.007],
            ),
            dtype=np.float64,
        )
        jaw_inner_half_gap = float(
            OmegaConf.select(
                self.cfg,
                "deploy.grasp_pose_visual.virtual_gripper.jaw_inner_half_gap",
                default=0.022,
            )
        )
        finger_tip_inset = float(
            OmegaConf.select(
                self.cfg,
                "deploy.grasp_pose_visual.virtual_gripper.finger_tip_inset",
                default=0.004,
            )
        )
        bridge_backoff = float(
            OmegaConf.select(
                self.cfg,
                "deploy.grasp_pose_visual.virtual_gripper.bridge_backoff",
                default=0.060,
            )
        )
        highlight_radius = float(
            OmegaConf.select(
                self.cfg,
                "deploy.grasp_pose_visual.virtual_gripper.highlight_radius",
                default=0.010,
            )
        )

        finger_center_z = -(finger_half_extents[2] - finger_tip_inset)
        finger_center_y = jaw_inner_half_gap + finger_half_extents[1]
        local_centers = (
            np.array([0.0, finger_center_y, finger_center_z], dtype=np.float64),
            np.array([0.0, -finger_center_y, finger_center_z], dtype=np.float64),
            np.array([0.0, 0.0, -bridge_backoff], dtype=np.float64),
        )
        half_extents = (
            finger_half_extents,
            finger_half_extents,
            bridge_half_extents,
        )

        for local_center, local_half_extents in zip(local_centers, half_extents):
            world_center = center_pos + rotation @ local_center
            if not add_visual_box(scene, world_center, local_half_extents, rotation, rgba):
                return

        if not add_visual_sphere(scene, center_pos, highlight_radius, highlight_rgba):
            return

        grasp_marker_lift = float(
            OmegaConf.select(
                self.cfg,
                "deploy.grasp_pose_visual.virtual_gripper.grasp_marker_lift",
                default=0.08,
            )
        )
        lifted_center = center_pos + np.array([0.0, 0.0, grasp_marker_lift], dtype=np.float64)
        if not add_visual_capsule(
            scene, center_pos, lifted_center, highlight_radius * 0.35, highlight_rgba
        ):
            return
        if not add_visual_sphere(scene, lifted_center, highlight_radius * 1.15, highlight_rgba):
            return

        tip_local_points = (
            np.array([0.0, jaw_inner_half_gap, -finger_tip_inset], dtype=np.float64),
            np.array([0.0, -jaw_inner_half_gap, -finger_tip_inset], dtype=np.float64),
        )
        for local_tip in tip_local_points:
            tip_world = center_pos + rotation @ local_tip
            if not add_visual_sphere(scene, tip_world, highlight_radius * 0.82, highlight_rgba):
                return

    def _get_motion_ref_points(self) -> Optional[np.ndarray]:
        ref_motion = getattr(self, "ref_motion", None)
        if ref_motion is None:
            return None
        if isinstance(ref_motion, torch.Tensor):
            if ref_motion.numel() == 0:
                return None
            points = ref_motion.detach().cpu().numpy()
        else:
            points = np.asarray(ref_motion)
        if points.ndim == 3:
            points = points[0]
        if points.ndim != 2 or points.shape[-1] != 3:
            return None
        return points.astype(np.float64, copy=False)

    def _build_reference_motion_qpos_for_visualization(
        self,
        ref_root_pos,
        ref_root_rot,
        ref_joint_pos,
        *,
        extra_reference_q: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        root_pos = (
            ref_root_pos.detach().cpu().numpy()
            if isinstance(ref_root_pos, torch.Tensor)
            else np.asarray(ref_root_pos)
        ).reshape(-1)
        root_rot_xyzw = (
            ref_root_rot.detach().cpu().numpy()
            if isinstance(ref_root_rot, torch.Tensor)
            else np.asarray(ref_root_rot)
        ).reshape(-1)
        dof_pos = (
            ref_joint_pos.detach().cpu().numpy()
            if isinstance(ref_joint_pos, torch.Tensor)
            else np.asarray(ref_joint_pos)
        ).reshape(-1)
        if root_pos.shape[0] < 3 or root_rot_xyzw.shape[0] < 4:
            return None

        qpos = self.model.qpos0.copy()
        qpos[:3] = root_pos[:3]
        qpos[3:7] = root_rot_xyzw[:4][[3, 0, 1, 2]]
        root_quat_norm = float(np.linalg.norm(qpos[3:7]))
        if not np.isfinite(root_quat_norm) or root_quat_norm <= 1e-8:
            return None
        qpos[3:7] /= root_quat_norm

        control_qpos_indices = np.asarray(self.control_qpos_indices, dtype=np.int64).reshape(-1)
        dof_count = min(control_qpos_indices.shape[0], dof_pos.shape[0])
        if dof_count > 0:
            qpos[control_qpos_indices[:dof_count]] = dof_pos[:dof_count]

        if (
            getattr(self, "extra_control_enabled", False)
            and len(getattr(self, "extra_control_qpos_indices", ())) > 0
        ):
            extra_indices = np.asarray(self.extra_control_qpos_indices, dtype=np.int64).reshape(-1)
            if extra_reference_q is not None:
                extra_target = np.asarray(extra_reference_q, dtype=np.float64).reshape(-1)
                extra_count = min(extra_indices.shape[0], extra_target.shape[0])
                qpos[extra_indices[:extra_count]] = extra_target[:extra_count]
            else:
                current_extra_reference_q = (
                    self.extra_control_reference_qpos_for_visualization()
                    if hasattr(self, "extra_control_reference_qpos_for_visualization")
                    else getattr(self, "extra_control_target_q", None)
                )
                if current_extra_reference_q is None:
                    qpos[extra_indices] = self.data.qpos[extra_indices]
                    current_extra_reference_q = None
                if current_extra_reference_q is not None:
                    extra_target = np.asarray(current_extra_reference_q, dtype=np.float64).reshape(
                        -1
                    )
                    extra_count = min(extra_indices.shape[0], extra_target.shape[0])
                    qpos[extra_indices[:extra_count]] = extra_target[:extra_count]

        if not np.isfinite(qpos).all():
            return None
        return qpos

    def get_reference_motion_qpos_for_visualization(self) -> Optional[np.ndarray]:
        ref_root_pos = getattr(self, "ref_root_pos", None)
        ref_root_rot = getattr(self, "ref_root_rot", None)
        ref_joint_pos = getattr(self, "ref_joint_pos", None)
        if ref_root_pos is None or ref_root_rot is None or ref_joint_pos is None:
            return None
        return self._build_reference_motion_qpos_for_visualization(
            ref_root_pos,
            ref_root_rot,
            ref_joint_pos,
        )

    def get_motion_lib_qpos_for_visualization_at_time(
        self,
        motion_lib,
        motion_ids,
        motion_time_s: float,
    ) -> Optional[np.ndarray]:
        if motion_lib is None or motion_ids is None:
            return None
        try:
            motion_time = torch.tensor(max(0.0, float(motion_time_s)), dtype=torch.float32)
            motion_res = motion_lib.get_motion_state(motion_ids, motion_time)
            extra_reference_q = None
            if hasattr(
                self,
                "extra_control_reference_qpos_at_motion_time_for_visualization",
            ):
                extra_reference_q = (
                    self.extra_control_reference_qpos_at_motion_time_for_visualization(
                        float(motion_time_s), motion_res.get("rg_rot_t")
                    )
                )
            elif hasattr(
                self, "extra_control_reference_qpos_from_body_rotations_for_visualization"
            ):
                extra_reference_q = (
                    self.extra_control_reference_qpos_from_body_rotations_for_visualization(
                        motion_res.get("rg_rot_t")
                    )
                )
            return self._build_reference_motion_qpos_for_visualization(
                motion_res.get("root_pos"),
                motion_res.get("root_rot"),
                motion_res.get("dof_pos"),
                extra_reference_q=extra_reference_q,
            )
        except Exception as exc:
            if not getattr(self, "_motion_lib_qpos_visualization_warned", False):
                logger.warning(f"Failed to build motion-lib qpos for visualization: {exc}")
                self._motion_lib_qpos_visualization_warned = True
            return None

    def _motion_ref_ghost_enabled(self) -> bool:
        value = OmegaConf.select(self.cfg, "deploy.motion_ref.ghost_enabled", default=False)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def _motion_ref_ghost_rgba(self) -> np.ndarray:
        color = np.asarray(
            OmegaConf.select(self.cfg, "deploy.motion_ref.ghost_color", default=[0, 210, 255]),
            dtype=np.float32,
        ).reshape(-1)
        alpha = float(OmegaConf.select(self.cfg, "deploy.motion_ref.ghost_alpha", default=0.34))
        if color.size >= 4:
            rgba = color[:4].copy()
            if np.max(np.abs(rgba[:3])) > 1.0:
                rgba[:3] /= 255.0
            if rgba[3] > 1.0:
                rgba[3] /= 255.0
            rgba[3] = alpha
            return rgba.astype(np.float32)
        if color.size < 3:
            color = np.array([0, 210, 255], dtype=np.float32)
        rgb = color[:3].copy()
        if np.max(np.abs(rgb)) > 1.0:
            rgb /= 255.0
        return np.array([rgb[0], rgb[1], rgb[2], alpha], dtype=np.float32)

    def _ensure_motion_ref_ghost_model(self) -> bool:
        if getattr(self, "_motion_ref_ghost_model", None) is not None:
            return True
        try:
            ghost_model = copy.deepcopy(self.model)
            ghost_model.geom_rgba[:] = self._motion_ref_ghost_rgba()
            for geom_id in range(int(ghost_model.ngeom)):
                body_id = int(ghost_model.geom_bodyid[geom_id])
                body_name = mujoco.mj_id2name(ghost_model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
                if body_id == 0 or body_name.startswith("scene_"):
                    ghost_model.geom_rgba[geom_id, 3] = 0.0
            self._motion_ref_ghost_model = ghost_model
            self._motion_ref_ghost_data = mujoco.MjData(ghost_model)
            self._motion_ref_ghost_vopt = mujoco.MjvOption()
            self._motion_ref_ghost_pert = mujoco.MjvPerturb()
            return True
        except Exception as exc:
            if not getattr(self, "_motion_ref_ghost_warned", False):
                logger.warning(f"Failed to initialize reference ghost robot: {exc}")
                self._motion_ref_ghost_warned = True
            return False

    def _append_motion_ref_ghost(self, scene) -> None:
        if not self._motion_ref_ghost_enabled():
            return
        if not self._ensure_motion_ref_ghost_model():
            return
        qpos = self.get_reference_motion_qpos_for_visualization()
        if qpos is None:
            return

        ghost_data = self._motion_ref_ghost_data
        ghost_model = self._motion_ref_ghost_model
        if qpos.shape[0] != ghost_data.qpos.shape[0]:
            if not getattr(self, "_motion_ref_ghost_qpos_warned", False):
                logger.warning(
                    "Reference ghost qpos shape mismatch: got {}, expected {}",
                    qpos.shape[0],
                    ghost_data.qpos.shape[0],
                )
                self._motion_ref_ghost_qpos_warned = True
            return
        ghost_data.qpos[:] = qpos
        mujoco.mj_forward(ghost_model, ghost_data)
        mujoco.mjv_addGeoms(
            ghost_model,
            ghost_data,
            self._motion_ref_ghost_vopt,
            self._motion_ref_ghost_pert,
            mujoco.mjtCatBit.mjCAT_DYNAMIC.value,
            scene,
        )

    def _append_motion_ref_visuals(self, scene):
        if not self._motion_ref_visualization_enabled():
            return

        points = self._get_motion_ref_points()
        if points is None or points.shape[0] == 0:
            return

        base_marker_count = int(getattr(self, "_ref_motion_base_marker_count", points.shape[0]))
        base_marker_count = min(base_marker_count, points.shape[0])
        point_radius = float(
            OmegaConf.select(self.cfg, "deploy.motion_ref.point_radius", default=0.018)
        )
        edge_radius = float(
            OmegaConf.select(self.cfg, "deploy.motion_ref.edge_radius", default=0.006)
        )
        point_rgba = np.array(
            OmegaConf.select(
                self.cfg, "deploy.motion_ref.point_rgba", default=[0.10, 0.96, 0.80, 0.72]
            ),
            dtype=np.float32,
        )
        root_rgba = np.array(
            OmegaConf.select(
                self.cfg, "deploy.motion_ref.root_rgba", default=[1.00, 0.78, 0.12, 0.95]
            ),
            dtype=np.float32,
        )
        extend_rgba = np.array(
            OmegaConf.select(
                self.cfg, "deploy.motion_ref.extend_rgba", default=[1.00, 0.42, 0.10, 0.90]
            ),
            dtype=np.float32,
        )
        edge_rgba = np.array(
            OmegaConf.select(
                self.cfg, "deploy.motion_ref.edge_rgba", default=[0.12, 0.62, 1.00, 0.30]
            ),
            dtype=np.float32,
        )

        edges = getattr(self, "_ref_motion_edges", ())
        required_geoms = points.shape[0] + len(edges)
        if scene.maxgeom - scene.ngeom < required_geoms and not getattr(
            self, "_motion_ref_geom_capacity_warned", False
        ):
            logger.warning(
                f"Motion ref visualization truncated: need {required_geoms} extra geoms, "
                f"scene has capacity for only {scene.maxgeom - scene.ngeom}."
            )
            self._motion_ref_geom_capacity_warned = True

        for parent_idx, child_idx in edges:
            if parent_idx >= points.shape[0] or child_idx >= points.shape[0]:
                continue
            if not add_visual_capsule(
                scene, points[parent_idx], points[child_idx], edge_radius, edge_rgba
            ):
                return

        for idx, point in enumerate(points):
            if idx == 0:
                rgba = root_rgba
                radius = point_radius * 1.30
            elif idx >= base_marker_count:
                rgba = extend_rgba
                radius = point_radius * 1.12
            else:
                rgba = point_rgba
                radius = point_radius
            if not add_visual_sphere(scene, point, radius, rgba):
                return

    def _configure_recording_options(self):
        recording_fps = getattr(self.cfg.deploy, "recording_fps", None)
        self.fps = int(recording_fps) if recording_fps is not None else 25

    def _initialize_phase_overlay(self):
        overlay_cfg = OmegaConf.select(self.cfg, "deploy.phase_overlay", default=None)
        self._phase_overlay_enabled = bool(
            overlay_cfg is not None and overlay_cfg.get("enabled", False)
        )
        self._phase_overlay_font = None
        self._phase_overlay_font_size = 26
        self._phase_overlay_margin = 18
        self._phase_overlay_phase_bounds = (
            ("IDLE", 0.0),
            ("APPROACH", 0.0),
            ("GRASP", 0.0),
            ("CLOSE", 0.0),
            ("LIFT", 1.0),
        )
        if not self._phase_overlay_enabled:
            return

        self._phase_overlay_font_size = int(overlay_cfg.get("font_size", 26))
        self._phase_overlay_margin = int(overlay_cfg.get("margin", 18))
        self._phase_overlay_phase_bounds = (
            ("IDLE", float(overlay_cfg.get("idle_end_phase", 0.0))),
            ("APPROACH", float(overlay_cfg.get("approach_end_phase", 0.0))),
            ("GRASP", float(overlay_cfg.get("grasp_end_phase", 0.0))),
            ("CLOSE", float(overlay_cfg.get("close_end_phase", 0.0))),
            ("LIFT", float(overlay_cfg.get("lift_end_phase", 1.0))),
        )
        try:
            self._phase_overlay_font = ImageFont.truetype(
                "DejaVuSans-Bold.ttf", self._phase_overlay_font_size
            )
        except Exception:
            self._phase_overlay_font = ImageFont.load_default()

    def _get_current_stage_label(self) -> str:
        if not getattr(self, "_phase_overlay_enabled", False):
            return ""
        runtime_stage = None
        if hasattr(self, "_current_post_motion_hand_stage_label"):
            runtime_stage = self._current_post_motion_hand_stage_label()
        if runtime_stage:
            return runtime_stage
        phase = float(np.clip(getattr(self, "ref_motion_phase", 0.0), 0.0, 1.0))
        for stage_name, end_phase in self._phase_overlay_phase_bounds:
            if phase <= end_phase + 1e-9:
                return stage_name
        return self._phase_overlay_phase_bounds[-1][0]

    def _annotate_recording_frame(self, frame: np.ndarray) -> np.ndarray:
        show_stage = bool(getattr(self, "_phase_overlay_enabled", False))
        show_grasp_legend = self._grasp_pose_visualization_enabled()
        show_ref_ghost_legend = self._motion_ref_ghost_enabled()
        if not show_stage and not show_grasp_legend and not show_ref_ghost_legend:
            return frame

        stage_label = self._get_current_stage_label() if show_stage else ""

        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image, "RGBA")
        margin = self._phase_overlay_margin
        font = self._phase_overlay_font
        y = margin
        lines = []
        if stage_label:
            lines.append(f"STAGE: {stage_label}")
        if show_grasp_legend:
            lines.append("GRASP TARGET: magenta dot, RGB axes; yellow dot=line is pregrasp")
        if show_ref_ghost_legend:
            lines.append("ACTUAL: opaque | REFERENCE: translucent cyan ghost")
        for text in lines:
            text_bbox = draw.textbbox((0, 0), text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
            box = (
                margin - 10,
                y - 8,
                margin + text_width + 10,
                y + text_height + 8,
            )
            draw.rounded_rectangle(box, radius=8, fill=(0, 0, 0, 150))
            draw.text((margin, y), text, font=font, fill=(255, 255, 255, 255))
            y += text_height + 20
        return np.asarray(image)

    def _annotate_dual_view_recording_frame(self, frame: np.ndarray) -> np.ndarray:
        if not bool(getattr(self, "_recording_dual_view", False)):
            return frame
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image, "RGBA")
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
        except Exception:
            font = ImageFont.load_default()
        split_x = int(getattr(self, "_recording_dual_view_split_x", frame.shape[1] // 2))
        draw.rectangle((0, 0, frame.shape[1], 42), fill=(0, 0, 0, 150))
        draw.text((16, 10), "Third-person · closed loop", font=font, fill=(255, 255, 255, 255))
        draw.text(
            (split_x + 16, 10),
            str(
                getattr(
                    self,
                    "_recording_secondary_view_label",
                    "First-person · closed loop",
                )
            ),
            font=font,
            fill=(255, 255, 255, 255),
        )
        draw.line((split_x, 0, split_x, frame.shape[0]), fill=(255, 255, 255, 110), width=2)
        return np.asarray(image)

    def _get_recording_step_limit(self) -> int | None:
        recording_steps = getattr(self.cfg.deploy, "recording_steps", None)
        if recording_steps is None:
            recording_steps = getattr(self.cfg.deploy, "rendering_steps", None)
        if recording_steps is None:
            return None
        if isinstance(recording_steps, str) and recording_steps.strip().lower() in {
            "",
            "null",
            "none",
        }:
            return None
        return int(recording_steps)

    def _initialize_recording_state(self, frame_size: tuple[int, int] | None = None):
        self._video_buffer = []
        # This cache is exclusively owned by get_groot_spatial_latest_image().
        # Offscreen video rendering has a different camera and must never
        # overwrite the frame that is sent to the VLA.
        self._groot_spatial_latest_ego_image = None
        # Keep the legacy attribute reset for callers from older runtime code.
        self._groot_spatial_latest_image = None
        self._groot_spatial_last_valid_ego_image = None
        self._groot_spatial_ego_bad_frame_count = 0
        self._recording_saved = False
        self._recording_step_limit = self._get_recording_step_limit()
        self._recording_control_steps = 0
        self._recording_elapsed_sim_time = 0.0
        self._recording_next_capture_time = 0.0
        if frame_size is not None:
            self._frame_size = frame_size

    @staticmethod
    def _is_valid_groot_spatial_ego_frame(frame: np.ndarray) -> tuple[bool, str]:
        """Reject known EGL readback corruption before it reaches the VLA."""
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            return False, f"invalid shape/dtype {frame.shape} {frame.dtype}"
        if not np.isfinite(frame).all():
            return False, "non-finite pixels"

        pixels = frame.astype(np.float32, copy=False)
        mean_value = float(pixels.mean())
        if mean_value < float(os.environ.get("GROOT_SPATIAL_EGO_MIN_MEAN", "1.0")):
            return False, f"near-black mean={mean_value:.3f}"

        max_tv = float(os.environ.get("GROOT_SPATIAL_EGO_MAX_TV", "50.0"))
        total_variation = float(
            np.abs(pixels[:, 1:] - pixels[:, :-1]).mean() + np.abs(pixels[1:] - pixels[:-1]).mean()
        )
        if total_variation > max_tv:
            return False, f"readback corruption tv={total_variation:.2f}>{max_tv:.2f}"
        return True, f"mean={mean_value:.2f},tv={total_variation:.2f}"

    def get_groot_spatial_latest_images(self):
        """Capture BOTH physical eyes at the same immutable MuJoCo query state."""
        import json

        from humanoidverse.deploy_gripper.real_deploy_camera import load_profile

        paths = json.loads(os.environ["GROOT_SPATIAL_STEREO_CAMERA_PROFILES"])
        if set(paths) != {"ego_left", "ego_right"}:
            raise ValueError("Stereo input requires both named physical cameras")
        profiles = getattr(self, "_aligned_stereo_profiles", None)
        if profiles is None:
            profiles = {key: load_profile(paths[key]) for key in ("ego_left", "ego_right")}
            for key, p in profiles.items():
                if p["source_camera"] != "head_camera_" + key.removeprefix("ego_"):
                    raise ValueError("Physical eye/profile mismatch")
                if p.get("video_source_crop_profile") != "stereo_outer_square_v1":
                    raise ValueError("Stereo runtime requires explicit outer-square profile")
            self._aligned_stereo_profiles = profiles
        frames = {
            key: self.get_groot_spatial_latest_image(profile_override=p, allow_fallback=False)
            for key, p in profiles.items()
        }
        if any(v is None or v.shape != (320, 320, 3) for v in frames.values()):
            raise RuntimeError(
                "A live stereo eye is missing; no mono duplication or stale fallback"
            )
        return frames

    def get_groot_spatial_latest_image(
        self, *, profile_override=None, allow_fallback=True
    ) -> np.ndarray | None:
        if not hasattr(self, "model") or not hasattr(self, "data"):
            return None
        profile_path = os.environ.get("GROOT_SPATIAL_EGO_CAMERA_PROFILE", "")
        profile = profile_override or getattr(self, "_aligned_ego_profile", None)
        if profile_path and profile is None:
            from humanoidverse.deploy_gripper.real_deploy_camera import load_profile

            profile = load_profile(profile_path)
            self._aligned_ego_profile = profile
        camera_name = profile["camera_name"] if profile else GROOT_EGO_CAMERA_NAME
        camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if camera_id < 0:
            if profile:
                raise ValueError(f"Required calibrated camera missing: {camera_name}")
            return None
        renderer = getattr(self, "_groot_spatial_ego_renderer", None)
        if renderer is None:
            width = max(16, int(os.environ.get("GROOT_SPATIAL_EGO_WIDTH", "320")))
            height = max(16, int(os.environ.get("GROOT_SPATIAL_EGO_HEIGHT", "240")))
            if profile:
                height, width, _ = profile["source_shape"]
            self.model.vis.global_.offwidth = max(int(self.model.vis.global_.offwidth), width)
            self.model.vis.global_.offheight = max(int(self.model.vis.global_.offheight), height)
            renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._groot_spatial_ego_renderer = renderer
            logger.info(
                "Initialized headless GR00T ego renderer: camera={}, size={}x{}",
                camera_name,
                width,
                height,
            )
        retries = max(0, int(os.environ.get("GROOT_SPATIAL_EGO_RENDER_RETRIES", "2")))
        last_reason = "render did not run"
        for attempt in range(retries + 1):
            renderer.update_scene(self.data, camera=camera_name)
            frame = np.array(renderer.render(), dtype=np.uint8, copy=True)
            if profile:
                from humanoidverse.deploy_gripper.real_deploy_camera import preprocess_rgb

                frame = preprocess_rgb(frame, profile)
            valid, reason = self._is_valid_groot_spatial_ego_frame(frame)
            if valid:
                self._groot_spatial_latest_ego_image = frame
                self._groot_spatial_latest_image = frame
                self._groot_spatial_last_valid_ego_image = frame
                return np.array(frame, copy=True)
            last_reason = reason
            self._groot_spatial_ego_bad_frame_count = (
                int(getattr(self, "_groot_spatial_ego_bad_frame_count", 0)) + 1
            )
            logger.warning(
                "Discarded corrupt GR00T ego frame (attempt {}/{}): {}",
                attempt + 1,
                retries + 1,
                reason,
            )

        fallback = getattr(self, "_groot_spatial_last_valid_ego_image", None)
        if allow_fallback and fallback is not None:
            logger.warning(
                "Reusing the previous valid GR00T ego frame after {} failed render attempt(s): {}",
                retries + 1,
                last_reason,
            )
            self._groot_spatial_latest_ego_image = np.array(fallback, copy=True)
            self._groot_spatial_latest_image = np.array(fallback, copy=True)
            return np.array(fallback, copy=True)
        logger.error(
            "No valid GR00T ego frame is available after {} failed render attempt(s): {}",
            retries + 1,
            last_reason,
        )
        return None

    def _initialize_groot_spatial_scene_object_recording(self) -> None:
        self._groot_spatial_scene_object_joints = []
        for object_name, body_id in sorted(self.reference_override_scene_body_ids.items()):
            if int(self.model.body_jntnum[body_id]) != 1:
                continue
            joint_id = int(self.model.body_jntadr[body_id])
            if int(self.model.jnt_type[joint_id]) != int(mujoco.mjtJoint.mjJNT_FREE):
                continue
            joint_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            self._groot_spatial_scene_object_joints.append(
                {
                    "object_name": str(object_name),
                    "joint_name": str(joint_name or f"joint_{joint_id}"),
                    "body_id": int(body_id),
                    "qpos_adr": int(self.model.jnt_qposadr[joint_id]),
                    "qvel_adr": int(self.model.jnt_dofadr[joint_id]),
                    "grasp_weld_ids": [
                        int(
                            mujoco.mj_name2id(
                                self.model,
                                mujoco.mjtObj.mjOBJ_EQUALITY,
                                equality_name,
                            )
                        )
                        for equality_name in (
                            f"groot_grasp_weld_{object_name}",
                            f"groot_grasp_weld_left_{object_name}",
                        )
                    ],
                }
            )

        # Free-joint objects (for example the bottle) are not enough to
        # reconstruct an articulated scene.  Record every non-robot hinge or
        # slide as a named scalar joint as well.  Task10 uses this for the
        # trash-can lid hinge and pedal slide.
        robot_joint_names = {
            "floating_base_joint",
            *[str(name) for name in getattr(self, "dof_names", [])],
            *[str(name) for name in getattr(self, "extra_control_dof_names", [])],
        }
        free_object_joint_names = {
            str(entry["joint_name"]) for entry in self._groot_spatial_scene_object_joints
        }
        self._groot_spatial_scene_articulated_joints = []
        for joint_id in range(int(self.model.njnt)):
            joint_type = int(self.model.jnt_type[joint_id])
            if joint_type not in {
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
            }:
                continue
            joint_name = str(
                mujoco.mj_id2name(
                    self.model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    joint_id,
                )
                or f"joint_{joint_id}"
            )
            if joint_name in robot_joint_names or joint_name in free_object_joint_names:
                continue
            body_id = int(self.model.jnt_bodyid[joint_id])
            body_name = str(
                mujoco.mj_id2name(
                    self.model,
                    mujoco.mjtObj.mjOBJ_BODY,
                    body_id,
                )
                or f"body_{body_id}"
            )
            self._groot_spatial_scene_articulated_joints.append(
                {
                    "joint_name": joint_name,
                    "body_name": body_name,
                    "joint_type": (
                        "hinge" if joint_type == int(mujoco.mjtJoint.mjJNT_HINGE) else "slide"
                    ),
                    "body_id": body_id,
                    "qpos_adr": int(self.model.jnt_qposadr[joint_id]),
                    "qvel_adr": int(self.model.jnt_dofadr[joint_id]),
                }
            )

    def get_groot_spatial_scene_object_metadata(self) -> dict[str, list[str]]:
        joints = getattr(self, "_groot_spatial_scene_object_joints", [])
        articulated = getattr(self, "_groot_spatial_scene_articulated_joints", [])
        return {
            "scene_object_names": [entry["object_name"] for entry in joints],
            "scene_object_joint_names": [entry["joint_name"] for entry in joints],
            "scene_articulated_joint_names": [entry["joint_name"] for entry in articulated],
            "scene_articulated_joint_body_names": [entry["body_name"] for entry in articulated],
            "scene_articulated_joint_types": [entry["joint_type"] for entry in articulated],
        }

    def get_groot_spatial_scene_object_state(self) -> dict[str, np.ndarray]:
        joints = getattr(self, "_groot_spatial_scene_object_joints", [])
        articulated = getattr(self, "_groot_spatial_scene_articulated_joints", [])
        state: dict[str, np.ndarray] = {}
        if joints:
            state.update(
                {
                    "scene_object_qpos": np.stack(
                        [
                            self.data.qpos[entry["qpos_adr"] : entry["qpos_adr"] + 7]
                            for entry in joints
                        ]
                    ).astype(np.float64, copy=True),
                    "scene_object_qvel": np.stack(
                        [
                            self.data.qvel[entry["qvel_adr"] : entry["qvel_adr"] + 6]
                            for entry in joints
                        ]
                    ).astype(np.float64, copy=True),
                    "scene_object_xpos": np.stack(
                        [self.data.xpos[entry["body_id"]] for entry in joints]
                    ).astype(np.float64, copy=True),
                    "scene_object_xquat_wxyz": np.stack(
                        [self.data.xquat[entry["body_id"]] for entry in joints]
                    ).astype(np.float64, copy=True),
                    "scene_grasp_constraint_active": np.asarray(
                        [
                            any(
                                bool(self.data.eq_active[equality_id])
                                for equality_id in entry["grasp_weld_ids"]
                                if equality_id >= 0
                            )
                            for entry in joints
                        ],
                        dtype=np.bool_,
                    ),
                }
            )
        if articulated:
            state.update(
                {
                    "scene_articulated_joint_qpos": np.asarray(
                        [self.data.qpos[entry["qpos_adr"]] for entry in articulated],
                        dtype=np.float64,
                    ),
                    "scene_articulated_joint_qvel": np.asarray(
                        [self.data.qvel[entry["qvel_adr"]] for entry in articulated],
                        dtype=np.float64,
                    ),
                    "scene_articulated_body_xpos": np.stack(
                        [self.data.xpos[entry["body_id"]] for entry in articulated]
                    ).astype(np.float64, copy=True),
                    "scene_articulated_body_xquat_wxyz": np.stack(
                        [self.data.xquat[entry["body_id"]] for entry in articulated]
                    ).astype(np.float64, copy=True),
                }
            )
        return state

    def get_pick_place_live_object_position(self, object_name: str) -> np.ndarray | None:
        body_id = self.reference_override_scene_body_ids.get(str(object_name), -1)
        if body_id < 0:
            return None
        position = np.asarray(self.data.xpos[body_id], dtype=np.float64)
        if position.shape != (3,) or not np.isfinite(position).all():
            return None
        return position.copy()

    def get_pick_place_live_object_pose(self, object_name: str) -> dict | None:
        body_id = self.reference_override_scene_body_ids.get(str(object_name), -1)
        if body_id < 0:
            return None
        position = np.asarray(self.data.xpos[body_id], dtype=np.float64)
        quaternion_wxyz = np.asarray(self.data.xquat[body_id], dtype=np.float64)
        if (
            position.shape != (3,)
            or quaternion_wxyz.shape != (4,)
            or not np.isfinite(position).all()
            or not np.isfinite(quaternion_wxyz).all()
        ):
            return None
        return {
            "position": position.copy(),
            "quaternion_wxyz": quaternion_wxyz.copy(),
        }

    def get_pick_place_live_object_velocity(self, object_name: str) -> dict | None:
        object_entry = next(
            (
                entry
                for entry in getattr(self, "_groot_spatial_scene_object_joints", [])
                if str(entry.get("object_name", entry.get("name", ""))) == str(object_name)
            ),
            None,
        )
        if not isinstance(object_entry, dict):
            return None
        qvel_adr = int(object_entry.get("qvel_adr", -1))
        if qvel_adr < 0:
            return None
        velocity = np.asarray(self.data.qvel[qvel_adr : qvel_adr + 6], dtype=np.float64)
        if velocity.shape != (6,) or not np.isfinite(velocity).all():
            return None
        return {
            "linear": velocity[:3].copy(),
            "angular": velocity[3:].copy(),
        }

    def disable_pick_place_gripper_collisions(
        self,
        gripper_side: str,
        object_name: str | None = None,
    ) -> dict:
        side = str(gripper_side).strip().lower()
        if side not in {"left", "right"}:
            return {"side": side, "disabled_geom_ids": [], "disabled_pair_ids": []}
        disabled_geom_ids: list[int] = []
        disabled_geom_names: list[str] = []
        for geom_id in range(int(self.model.ngeom)):
            body_id = int(self.model.geom_bodyid[geom_id])
            body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
            if not any(
                body_name.startswith(f"{side}_{link_prefix}")
                for link_prefix in ("shoulder_", "elbow_", "wrist_", "hand_")
            ):
                continue
            self.model.geom_contype[geom_id] = 0
            self.model.geom_conaffinity[geom_id] = 0
            disabled_geom_ids.append(geom_id)
            disabled_geom_names.append(
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
                or f"geom_{geom_id}@{body_name}"
            )
        disabled_geom_id_set = set(disabled_geom_ids)
        object_body_id = self.reference_override_scene_body_ids.get(str(object_name), -1)
        disabled_pair_ids: list[int] = []
        for pair_id in range(int(self.model.npair)):
            geom1_id = int(self.model.pair_geom1[pair_id])
            geom2_id = int(self.model.pair_geom2[pair_id])
            pair_geom_ids = (geom1_id, geom2_id)
            has_gripper_geom = any(geom_id in disabled_geom_id_set for geom_id in pair_geom_ids)
            has_object_geom = object_body_id >= 0 and any(
                int(self.model.geom_bodyid[geom_id]) == object_body_id for geom_id in pair_geom_ids
            )
            if not (has_gripper_geom and has_object_geom):
                continue
            # Explicit contact pairs override geom collision masks. A large
            # gap keeps diagnostics visible but marks the contacts inactive
            # (efc_address=-1), so they cannot apply release impulses.
            self.model.pair_gap[pair_id] = 1.0e6
            disabled_pair_ids.append(pair_id)
        mujoco.mj_forward(self.model, self.data)
        result = {
            "side": side,
            "disabled_geom_ids": disabled_geom_ids,
            "disabled_geom_names": disabled_geom_names,
            "disabled_pair_ids": disabled_pair_ids,
        }
        logger.info(
            "Disabled {} gripper/wrist collisions before object release: geoms={}, explicit_pairs={}",
            side,
            disabled_geom_names,
            disabled_pair_ids,
        )
        return result

    def disable_pick_place_robot_table_collisions(self) -> dict:
        disabled_geom_ids: list[int] = []
        disabled_geom_names: list[str] = []
        for geom_id in range(int(self.model.ngeom)):
            geom_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            if not (geom_name.startswith("scene_") and geom_name.endswith("_table_top")):
                continue
            self.model.geom_contype[geom_id] = 0
            self.model.geom_conaffinity[geom_id] = 0
            disabled_geom_ids.append(geom_id)
            disabled_geom_names.append(geom_name)
        mujoco.mj_forward(self.model, self.data)
        result = {
            "disabled_geom_ids": disabled_geom_ids,
            "disabled_geom_names": disabled_geom_names,
        }
        logger.info(
            "Disabled generic robot-table collisions for round-trip handoff; "
            "explicit bottle-table pairs remain active: {}",
            disabled_geom_names,
        )
        return result

    def stabilize_pick_place_released_object_pose(
        self,
        object_name: str,
        position: Any,
        quaternion_wxyz: Any,
    ) -> dict | None:
        object_entry = next(
            (
                entry
                for entry in getattr(self, "_groot_spatial_scene_object_joints", [])
                if str(entry.get("object_name", entry.get("name", ""))) == str(object_name)
            ),
            None,
        )
        if not isinstance(object_entry, dict):
            return None
        position_np = np.asarray(position, dtype=np.float64)
        quaternion_np = np.asarray(quaternion_wxyz, dtype=np.float64)
        if position_np.shape != (3,) or quaternion_np.shape != (4,):
            return None
        quaternion_norm = float(np.linalg.norm(quaternion_np))
        if (
            not np.isfinite(position_np).all()
            or not np.isfinite(quaternion_norm)
            or quaternion_norm <= 1e-12
        ):
            return None
        quaternion_np = quaternion_np / quaternion_norm
        qpos_adr = int(object_entry["qpos_adr"])
        qvel_adr = int(object_entry["qvel_adr"])
        self.data.qpos[qpos_adr : qpos_adr + 3] = position_np
        self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = quaternion_np
        self.data.qvel[qvel_adr : qvel_adr + 6] = 0.0
        self.data.qacc[qvel_adr : qvel_adr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.data.qvel[qvel_adr : qvel_adr + 6] = 0.0
        self.data.qacc[qvel_adr : qvel_adr + 6] = 0.0
        live_pose = self.get_pick_place_live_object_pose(object_name)
        object_body_id = self.reference_override_scene_body_ids.get(str(object_name), -1)
        object_geom_ids = {
            geom_id
            for geom_id in range(int(self.model.ngeom))
            if int(self.model.geom_bodyid[geom_id]) == object_body_id
        }
        release_contacts: list[dict[str, Any]] = []
        for contact_index in range(int(self.data.ncon)):
            contact = self.data.contact[contact_index]
            if int(contact.efc_address) < 0:
                continue
            geom1_id = int(contact.geom1)
            geom2_id = int(contact.geom2)
            if geom1_id not in object_geom_ids and geom2_id not in object_geom_ids:
                continue
            release_contacts.append(
                {
                    "geom1": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom1_id),
                    "geom2": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom2_id),
                    "distance": float(contact.dist),
                }
            )
        result = {
            "position": None if live_pose is None else live_pose["position"].tolist(),
            "quaternion_wxyz": None if live_pose is None else live_pose["quaternion_wxyz"].tolist(),
            "contacts": release_contacts,
        }
        logger.info(
            "Stabilized released object free joint at the verified hover pose: object={}, position={}, contacts={}",
            object_name,
            result["position"],
            release_contacts,
        )
        return result

    def measure_pick_place_grasp_transform(
        self,
        object_name: str,
        gripper_side: str,
    ) -> dict | None:
        """Measure the live gripper-center→object transform without changing physics."""

        side = str(gripper_side).strip().lower()
        if side not in {"left", "right"}:
            return None
        center_site_name = (
            LEFT_GRIPPER_CENTER_SITE_NAME if side == "left" else RIGHT_GRIPPER_CENTER_SITE_NAME
        )
        object_body_id = self.reference_override_scene_body_ids.get(str(object_name), -1)
        center_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, center_site_name)
        if object_body_id < 0 or center_site_id < 0:
            return None

        gripper_pos = np.asarray(self.data.site_xpos[center_site_id], dtype=np.float64)
        object_pos = np.asarray(self.data.xpos[object_body_id], dtype=np.float64)
        gripper_quat_xyzw = R.from_matrix(
            np.asarray(self.data.site_xmat[center_site_id], dtype=np.float64).reshape(3, 3)
        ).as_quat()
        gripper_quat_wxyz = gripper_quat_xyzw[[3, 0, 1, 2]]
        object_quat_wxyz = np.asarray(self.data.xquat[object_body_id], dtype=np.float64)
        gripper_rot = R.from_quat(gripper_quat_wxyz[[1, 2, 3, 0]])
        object_rot = R.from_quat(object_quat_wxyz[[1, 2, 3, 0]])
        relative_pos = gripper_rot.inv().apply(object_pos - gripper_pos)
        relative_quat_xyzw = (gripper_rot.inv() * object_rot).as_quat()
        relative_quat_wxyz = relative_quat_xyzw[[3, 0, 1, 2]]
        return {
            "active": False,
            "source": "measured_physical_contact",
            "relative_position": relative_pos.tolist(),
            "relative_quaternion_wxyz": relative_quat_wxyz.tolist(),
        }

    def activate_pick_place_grasp_constraint(
        self, object_name: str, gripper_side: str
    ) -> dict | None:
        side = str(gripper_side).strip().lower()
        if side not in {"left", "right"}:
            return None
        equality_name = (
            f"groot_grasp_weld_left_{object_name}"
            if side == "left"
            else f"groot_grasp_weld_{object_name}"
        )
        equality_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, equality_name)
        transform = self.measure_pick_place_grasp_transform(object_name, side)
        if equality_id < 0 or not isinstance(transform, dict):
            return None
        relative_pos = np.asarray(transform["relative_position"], dtype=np.float64)
        relative_quat_wxyz = np.asarray(transform["relative_quaternion_wxyz"], dtype=np.float64)
        self.model.eq_data[equality_id, 0:3] = 0.0
        self.model.eq_data[equality_id, 3:10] = np.concatenate([relative_pos, relative_quat_wxyz])
        self.data.eq_active[equality_id] = 1
        mujoco.mj_forward(self.model, self.data)
        result = {
            "name": equality_name,
            "equality_id": int(equality_id),
            "active": bool(self.data.eq_active[equality_id]),
            "relative_position": relative_pos.tolist(),
            "relative_quaternion_wxyz": relative_quat_wxyz.tolist(),
        }
        logger.info(
            "Activated post-contact grasp constraint: name={}, equality_id={}, active={}, relative_position={}",
            equality_name,
            int(equality_id),
            result["active"],
            result["relative_position"],
        )
        return result

    def deactivate_pick_place_grasp_constraint(
        self,
        object_name: str,
        gripper_side: str,
        *,
        preserve_object_velocity: bool = False,
    ) -> dict | None:
        side = str(gripper_side).strip().lower()
        if side not in {"left", "right"}:
            return None
        equality_name = (
            f"groot_grasp_weld_left_{object_name}"
            if side == "left"
            else f"groot_grasp_weld_{object_name}"
        )
        equality_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, equality_name)
        if equality_id < 0:
            return None
        object_entry = next(
            (
                entry
                for entry in getattr(self, "_groot_spatial_scene_object_joints", [])
                if str(entry.get("object_name", entry.get("name", ""))) == str(object_name)
            ),
            None,
        )
        released_qvel = None
        if isinstance(object_entry, dict):
            qvel_adr = int(object_entry.get("qvel_adr", -1))
            if qvel_adr >= 0:
                released_qvel = np.asarray(
                    self.data.qvel[qvel_adr : qvel_adr + 6], dtype=np.float64
                ).copy()
                if not preserve_object_velocity:
                    self.data.qvel[qvel_adr : qvel_adr + 6] = 0.0
        self.data.eq_active[equality_id] = 0
        mujoco.mj_forward(self.model, self.data)
        if isinstance(object_entry, dict):
            qvel_adr = int(object_entry.get("qvel_adr", -1))
            if qvel_adr >= 0:
                if not preserve_object_velocity:
                    self.data.qvel[qvel_adr : qvel_adr + 6] = 0.0
                    mujoco.mj_forward(self.model, self.data)
        live_pose = self.get_pick_place_live_object_pose(object_name)
        result = {
            "name": equality_name,
            "equality_id": int(equality_id),
            "active": bool(self.data.eq_active[equality_id]),
            "released_qvel": None if released_qvel is None else released_qvel.tolist(),
            "preserved_object_velocity": bool(preserve_object_velocity),
            "position": None if live_pose is None else live_pose["position"].tolist(),
            "quaternion_wxyz": None if live_pose is None else live_pose["quaternion_wxyz"].tolist(),
        }
        logger.info(
            "Deactivated post-contact grasp constraint: name={}, equality_id={}, active={}, "
            "position={}, released_qvel={}, preserved_object_velocity={}",
            equality_name,
            int(equality_id),
            result["active"],
            result["position"],
            result["released_qvel"],
            result["preserved_object_velocity"],
        )
        return result

    def _sanitize_video_suffix(self, suffix: str | None = None) -> str:
        if suffix is None:
            return ""
        cleaned = "".join(
            ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(suffix).strip().lower()
        )
        cleaned = cleaned.strip("_")
        cleaned = _truncate_filename_component(cleaned, max_len=80)
        if not cleaned:
            return ""
        return f"_{cleaned}"

    def _make_video_output_path(self, suffix: str | None = None) -> Path:
        model_path: Path = self.cfg.checkpoint
        model_id = model_path.stem.replace("model_", "ckpt_")
        suffix_part = self._sanitize_video_suffix(suffix)
        video_path: Path = (
            model_path.parent.parent
            / "renderings"
            / model_id
            / f"video_{time.strftime('%Y%m%d_%H%M%S')}{suffix_part}.mp4"
        )
        video_path.parent.mkdir(parents=True, exist_ok=True)
        return video_path

    def _write_video_buffer(self, video_path: Path) -> Path:
        video_path = Path(video_path)
        video_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(
            video_path, self._video_buffer, fps=self.fps, macro_block_size=self.macro_block_size
        )
        self._last_recording_video_path = str(video_path)
        logger.info(f"Video saved to {video_path}")
        return video_path

    def save_recording_snapshot(self, suffix: str | None = None) -> Path | None:
        if not getattr(self, "is_recording", False):
            return None
        if not hasattr(self, "_video_buffer") or len(self._video_buffer) == 0:
            logger.warning("No video buffer available for snapshot saving")
            return None

        video_path = self._make_video_output_path(suffix=suffix)
        return self._write_video_buffer(video_path)

    def _save_recording_video(self) -> Path | None:
        if not getattr(self, "is_recording", False):
            return None
        if getattr(self, "_recording_saved", False):
            return None
        stream_writer = getattr(self, "_recording_stream_writer", None)
        if stream_writer is not None:
            video_path = getattr(self, "_recording_video_output_path", None)
            if video_path is None:
                video_path = self._make_video_output_path(
                    getattr(self, "_recording_video_suffix", None)
                )
            video_path = Path(video_path)
            stream_writer.close()
            self._recording_stream_writer = None
            self._last_recording_video_path = str(video_path)
            self._recording_saved = True
            self._recording_video_output_path = None
            self._recording_video_suffix = None
            logger.info(f"Video saved to {video_path}")
            return video_path
        if not hasattr(self, "_video_buffer") or len(self._video_buffer) == 0:
            logger.warning("No video buffer available for saving")
            return None

        video_path = getattr(self, "_recording_video_output_path", None)
        if video_path is None:
            video_path = self._make_video_output_path(
                getattr(self, "_recording_video_suffix", None)
            )
        else:
            video_path = Path(video_path)
        self._write_video_buffer(video_path)
        self._recording_saved = True
        self._recording_video_output_path = None
        self._recording_video_suffix = None
        return video_path

    def finalize_recording(self) -> Path | None:
        video_path = self._save_recording_video()
        offscreen_renderer = getattr(self, "_offscreen_renderer", None)
        if offscreen_renderer is not None:
            offscreen_renderer.close()
            self._offscreen_renderer = None
        offscreen_ego_renderer = getattr(self, "_offscreen_ego_renderer", None)
        if offscreen_ego_renderer is not None:
            offscreen_ego_renderer.close()
            self._offscreen_ego_renderer = None
        return video_path

    def _restore_web_video_recording_state(self) -> None:
        restore_state = getattr(self, "_recording_restore_state", {}) or {}
        OmegaConf.set_struct(self.cfg, False)
        self.cfg.deploy.render = bool(restore_state.get("deploy_render", False))
        self.cfg.deploy.offscreen_video = bool(restore_state.get("deploy_offscreen_video", False))
        self.cfg.recording = bool(restore_state.get("cfg_recording", False))
        self.is_render = bool(restore_state.get("is_render", False))
        self.is_recording = False
        self._recording_step_limit = None
        self._recording_pending_setup = False
        self._recording_stop_after_save = True
        self._recording_restore_state = None
        self._web_pick_video_visuals_enabled = False
        self._web_pick_video_stop_on_pick_grasp = False
        self._web_pick_video_grasp_done_counter = 0

    def _abort_pending_web_video_recording(self, exc: Exception) -> None:
        self._last_recording_error = str(exc)
        stream_writer = getattr(self, "_recording_stream_writer", None)
        if stream_writer is not None:
            try:
                stream_writer.close()
            except Exception:
                pass
            self._recording_stream_writer = None
        offscreen_renderer = getattr(self, "_offscreen_renderer", None)
        if offscreen_renderer is not None:
            try:
                offscreen_renderer.close()
            except Exception:
                pass
            self._offscreen_renderer = None
        offscreen_ego_renderer = getattr(self, "_offscreen_ego_renderer", None)
        if offscreen_ego_renderer is not None:
            try:
                offscreen_ego_renderer.close()
            except Exception:
                pass
            self._offscreen_ego_renderer = None
        self._restore_web_video_recording_state()
        self._recording_video_output_path = None
        self._recording_video_suffix = None

    def _activate_pending_web_video_recording(self) -> bool:
        if not bool(getattr(self, "_recording_pending_setup", False)):
            return True
        video_path = getattr(self, "_recording_video_output_path", None)
        if video_path is None:
            video_path = self._make_video_output_path(
                getattr(self, "_recording_video_suffix", None)
            )
            self._recording_video_output_path = video_path
        video_path = Path(video_path)
        try:
            offscreen_renderer = getattr(self, "_offscreen_renderer", None)
            if offscreen_renderer is not None:
                offscreen_renderer.close()
                self._offscreen_renderer = None
            self._setup_offscreen_renderer()
            self._recording_stream_writer = imageio.get_writer(
                str(video_path),
                fps=int(self.fps),
                codec="libx264",
                quality=8,
                macro_block_size=self.macro_block_size,
            )
            self._recording_pending_setup = False
            self._last_recording_error = ""
        except Exception as exc:
            self._abort_pending_web_video_recording(exc)
            logger.exception(f"Failed to start web MuJoCo HD video recording: {exc}")
            return False
        logger.info(
            "Started web MuJoCo HD video recording: path={}, steps={}, fps={}, size={}x{}",
            video_path,
            getattr(self, "_recording_step_limit", None),
            int(self.fps),
            int(getattr(self.cfg.deploy, "offscreen_width", 1920)),
            int(getattr(self.cfg.deploy, "offscreen_height", 1080)),
        )
        return True

    def start_web_video_recording(
        self,
        *,
        steps: int = 1200,
        fps: int = 30,
        width: int = 1920,
        height: int = 1080,
        suffix: str = "pick_grasp_hd",
        output_path: str | Path | None = None,
        stop_on_pick_grasp: bool = True,
        post_grasp_hold_steps: int = 45,
        web_pick_visuals: bool = True,
    ) -> dict[str, object]:
        if (
            bool(getattr(self, "is_recording", False))
            and bool(OmegaConf.select(self.cfg, "deploy.offscreen_video", default=False))
        ) or bool(getattr(self, "_recording_pending_setup", False)):
            raise RuntimeError("MuJoCo video recording is already active")

        steps = max(1, int(steps))
        fps = max(1, int(fps))
        width = max(int(self.macro_block_size), int(width))
        height = max(int(self.macro_block_size), int(height))
        if output_path is None:
            video_path = self._make_video_output_path(suffix=suffix)
        else:
            video_path = Path(output_path)
            if not video_path.is_absolute():
                video_path = (Path.cwd() / video_path).resolve()
            video_path.parent.mkdir(parents=True, exist_ok=True)

        self._recording_restore_state = {
            "deploy_render": bool(OmegaConf.select(self.cfg, "deploy.render", default=False)),
            "deploy_offscreen_video": bool(
                OmegaConf.select(self.cfg, "deploy.offscreen_video", default=False)
            ),
            "cfg_recording": bool(getattr(self.cfg, "recording", False)),
            "is_render": bool(getattr(self, "is_render", False)),
        }

        OmegaConf.set_struct(self.cfg, False)
        self.cfg.deploy.render = True
        self.cfg.recording = True
        self.cfg.deploy.recording_steps = int(steps)
        self.cfg.deploy.recording_fps = int(fps)
        self.cfg.deploy.offscreen_width = int(width)
        self.cfg.deploy.offscreen_height = int(height)

        self.is_recording = True
        self._recording_stop_after_save = False
        self._recording_video_suffix = suffix
        self._recording_video_output_path = video_path
        self._last_recording_video_path = None
        self._last_recording_error = ""
        self._recording_pending_setup = True
        self._web_pick_video_visuals_enabled = bool(web_pick_visuals)
        self._web_pick_video_stop_on_pick_grasp = bool(stop_on_pick_grasp)
        self._web_pick_video_post_grasp_hold_steps = max(0, int(post_grasp_hold_steps))
        self._web_pick_video_grasp_done_counter = 0

        self.cfg.deploy.offscreen_video = True
        self.is_render = True
        logger.info(
            "Queued web MuJoCo HD video recording setup on control thread: path={}, steps={}, fps={}, size={}x{}",
            video_path,
            steps,
            fps,
            width,
            height,
        )
        return {
            "active": True,
            "pending": True,
            "output_path": str(video_path),
            "steps": int(steps),
            "fps": int(fps),
            "width": int(width),
            "height": int(height),
            "stop_on_pick_grasp": bool(stop_on_pick_grasp),
            "post_grasp_hold_steps": int(post_grasp_hold_steps),
        }

    def get_web_video_recording_status(self) -> dict[str, object]:
        pending = bool(getattr(self, "_recording_pending_setup", False))
        active = pending or (
            bool(getattr(self, "is_recording", False))
            and bool(OmegaConf.select(self.cfg, "deploy.offscreen_video", default=False))
        )
        return {
            "active": active,
            "pending": pending,
            "control_steps": int(getattr(self, "_recording_control_steps", 0)),
            "step_limit": getattr(self, "_recording_step_limit", None),
            "output_path": str(getattr(self, "_recording_video_output_path", "") or ""),
            "last_output_path": str(getattr(self, "_last_recording_video_path", "") or ""),
            "error": str(getattr(self, "_last_recording_error", "") or ""),
            "stop_on_pick_grasp": bool(getattr(self, "_web_pick_video_stop_on_pick_grasp", False)),
            "post_grasp_done_steps": int(getattr(self, "_web_pick_video_grasp_done_counter", 0)),
        }

    def _web_pick_video_should_stop_after_grasp(self) -> bool:
        if not bool(getattr(self, "_web_pick_video_stop_on_pick_grasp", False)):
            return False
        state = getattr(self, "_pick_place_sequence", None)
        if not isinstance(state, dict):
            self._web_pick_video_grasp_done_counter = 0
            return False
        stage = str(state.get("stage", ""))
        grasp_done = bool(state.get("has_object", False)) and stage in {
            "pick_test_done",
            "warmup_to_place",
            "stabilize_place_motion",
            "track_place_motion",
        }
        if not grasp_done:
            self._web_pick_video_grasp_done_counter = 0
            return False
        self._web_pick_video_grasp_done_counter = (
            int(getattr(self, "_web_pick_video_grasp_done_counter", 0)) + 1
        )
        required_steps = max(0, int(getattr(self, "_web_pick_video_post_grasp_hold_steps", 45)))
        return self._web_pick_video_grasp_done_counter >= required_steps

    def _finish_web_or_offscreen_recording(self, reason: str) -> None:
        print("", flush=True)
        joint_names = [
            name.strip()
            for name in os.environ.get("MUJOCO_RECORDING_FINAL_JOINT_NAMES", "").split(",")
            if name.strip()
        ]
        site_names = [
            name.strip()
            for name in os.environ.get("MUJOCO_RECORDING_FINAL_SITE_NAMES", "").split(",")
            if name.strip()
        ]
        body_names = [
            name.strip()
            for name in os.environ.get("MUJOCO_RECORDING_FINAL_BODY_NAMES", "").split(",")
            if name.strip()
        ]
        if joint_names or site_names or body_names:
            final_state: dict[str, object] = {
                "control_steps": int(getattr(self, "_recording_control_steps", 0))
            }
            final_joints: dict[str, float | None] = {}
            for name in joint_names:
                joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                final_joints[name] = (
                    None
                    if joint_id < 0
                    else float(self.data.qpos[int(self.model.jnt_qposadr[joint_id])])
                )
            final_sites: dict[str, list[float] | None] = {}
            for name in site_names:
                site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
                final_sites[name] = (
                    None
                    if site_id < 0
                    else np.asarray(self.data.site_xpos[site_id], dtype=np.float64).tolist()
                )
            final_bodies: dict[str, list[float] | None] = {}
            for name in body_names:
                body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
                final_bodies[name] = (
                    None
                    if body_id < 0
                    else np.asarray(self.data.xpos[body_id], dtype=np.float64).tolist()
                )
            final_state["joints"] = final_joints
            final_state["sites"] = final_sites
            final_state["bodies"] = final_bodies
            pedal_contact = getattr(self, "_task10_pedal_contact_diagnostics", None)
            if pedal_contact is not None:
                final_state["task10_pedal_contact"] = dict(pedal_contact)
            logger.info(
                "MuJoCo recording final named state: {}", json.dumps(final_state, sort_keys=True)
            )
        logger.info(f"{reason}; saving offscreen video.")
        video_path = self.finalize_recording()
        if bool(getattr(self, "_recording_stop_after_save", True)):
            self._stop_requested = True
        else:
            self._restore_web_video_recording_state()
            logger.info(f"Web MuJoCo video recording complete: {video_path}")

    def _setup_offscreen_renderer(self):
        self._configure_recording_options()
        width = int(getattr(self.cfg.deploy, "offscreen_width", 1920))
        height = int(getattr(self.cfg.deploy, "offscreen_height", 1080))
        self.model.vis.global_.offwidth = width
        self.model.vis.global_.offheight = height
        dual_view_requested = str(
            os.environ.get("MUJOCO_RECORDING_DUAL_VIEW", "false")
        ).strip().lower() in {"1", "true", "yes", "on"}
        secondary_view = (
            str(os.environ.get("MUJOCO_RECORDING_SECONDARY_VIEW", "ego")).strip().lower()
        )
        ego_camera_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            GROOT_EGO_CAMERA_NAME,
        )
        pedal_view_requested = secondary_view in {"pedal", "pedal_closeup", "pedal-closeup"}
        grasp_view_requested = secondary_view in {"grasp", "grasp_closeup", "grasp-closeup"}
        drop_view_requested = secondary_view in {
            "drop",
            "drop_closeup",
            "drop-closeup",
            "bin",
            "bin_closeup",
            "bin-closeup",
        }
        drawer_view_requested = secondary_view in {
            "drawer",
            "drawer_closeup",
            "drawer-closeup",
            "handle",
            "handle_closeup",
            "handle-closeup",
        }
        fixed_secondary_view_requested = (
            pedal_view_requested
            or grasp_view_requested
            or drop_view_requested
            or drawer_view_requested
        )
        self._recording_dual_view = bool(
            dual_view_requested and (fixed_secondary_view_requested or ego_camera_id >= 0)
        )
        if dual_view_requested and not fixed_secondary_view_requested and ego_camera_id < 0:
            logger.warning(
                "Dual-view recording requested, but camera {} is unavailable; recording third-person only.",
                GROOT_EGO_CAMERA_NAME,
            )
        third_width = width // 2 if self._recording_dual_view else width
        ego_width = width - third_width
        self._recording_dual_view_split_x = third_width
        self._offscreen_camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self.model, self._offscreen_camera)
        self._apply_front_camera(self._offscreen_camera)
        self._offscreen_renderer = mujoco.Renderer(
            self.model,
            height=height,
            width=third_width,
        )
        # Reuse one EGL renderer for both views. Multiple live renderers that
        # alternate readback on the same model can corrupt one stream after a
        # few hundred frames on the headless driver used by this runtime.
        self._offscreen_ego_renderer = None
        self._recording_secondary_camera = None
        self._recording_secondary_view_label = "First-person · closed loop"
        if self._recording_dual_view and fixed_secondary_view_requested:
            secondary_camera = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(self.model, secondary_camera)
            secondary_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            if pedal_view_requested:
                default_lookat = (1.22, -0.62, 0.12)
            elif drawer_view_requested:
                default_lookat = (0.69, -0.62, 0.58)
            elif drop_view_requested:
                default_lookat = (0.90, -0.62, 0.72)
            else:
                default_lookat = (0.625, -0.11, 0.81)
            secondary_camera.lookat[:] = np.asarray(
                [
                    float(os.environ.get("MUJOCO_RECORDING_SECONDARY_LOOKAT_X", default_lookat[0])),
                    float(os.environ.get("MUJOCO_RECORDING_SECONDARY_LOOKAT_Y", default_lookat[1])),
                    float(os.environ.get("MUJOCO_RECORDING_SECONDARY_LOOKAT_Z", default_lookat[2])),
                ],
                dtype=np.float64,
            )
            secondary_camera.distance = float(
                os.environ.get(
                    "MUJOCO_RECORDING_SECONDARY_DISTANCE",
                    (
                        "0.72"
                        if pedal_view_requested
                        else "0.90"
                        if drawer_view_requested
                        else "0.90"
                        if drop_view_requested
                        else "0.70"
                    ),
                )
            )
            secondary_camera.azimuth = float(
                os.environ.get(
                    "MUJOCO_RECORDING_SECONDARY_AZIMUTH",
                    (
                        "90"
                        if drawer_view_requested
                        else "135"
                        if (pedal_view_requested or drop_view_requested)
                        else "180"
                    ),
                )
            )
            secondary_camera.elevation = float(
                os.environ.get(
                    "MUJOCO_RECORDING_SECONDARY_ELEVATION",
                    (
                        "-22"
                        if pedal_view_requested
                        else "-22"
                        if drawer_view_requested
                        else "-35"
                        if drop_view_requested
                        else "-15"
                    ),
                )
            )
            self._recording_secondary_camera = secondary_camera
            if pedal_view_requested:
                self._recording_secondary_view_label = "Pedal close-up · closed loop"
            elif drawer_view_requested:
                self._recording_secondary_view_label = "Handle drawer close-up · closed loop"
            elif drop_view_requested:
                self._recording_secondary_view_label = "Bin drop close-up · closed loop"
            else:
                self._recording_secondary_view_label = "Grasp close-up · closed loop"
        if self._recording_dual_view:
            logger.info(
                "Dual-view closed-loop recording enabled: third-person={}x{}, secondary={}x{} view={}",
                third_width,
                height,
                ego_width,
                height,
                (
                    "pedal"
                    if pedal_view_requested
                    else "drawer"
                    if drawer_view_requested
                    else "drop"
                    if drop_view_requested
                    else "grasp"
                    if grasp_view_requested
                    else GROOT_EGO_CAMERA_NAME
                ),
            )

        if self.is_recording:
            logger.info("Recording is True (offscreen)")
            recording_output_path = os.environ.get("MUJOCO_RECORDING_OUTPUT_PATH", "").strip()
            if recording_output_path:
                output_path = Path(recording_output_path).expanduser()
                if not output_path.is_absolute():
                    output_path = (Path.cwd() / output_path).resolve()
                output_path.parent.mkdir(parents=True, exist_ok=True)
                self._recording_video_output_path = output_path
            self._initialize_recording_state(
                frame_size=(
                    height // self.macro_block_size * self.macro_block_size,
                    width // self.macro_block_size * self.macro_block_size,
                )
            )
            if self._recording_step_limit is not None:
                logger.info(
                    f"Offscreen recording will auto-save and exit after {self._recording_step_limit} "
                    f"control steps at {self.fps} fps."
                )
            else:
                logger.info(
                    "Offscreen recording has no step limit and will stop when the task exits."
                )
        else:
            self._recording_step_limit = None

    def _render_offscreen_frame(self):
        if getattr(self, "_offscreen_renderer", None) is None:
            logger.warning(
                "Offscreen renderer is unavailable; disabling offscreen video rendering."
            )
            self._restore_web_video_recording_state()
            return
        if self.is_recording:
            self._recording_control_steps += 1
            # Physics/control runs at 50 Hz, while review videos are commonly
            # requested at a lower frame rate. Avoid an expensive EGL render
            # on control steps that cannot contribute an output frame.
            self._recording_elapsed_sim_time += float(self.dt)
            capture_dt = 1.0 / float(self.fps)
            if self._recording_next_capture_time > self._recording_elapsed_sim_time + 1e-9:
                return

        self._update_dynamic_camera(self._offscreen_camera)
        self._offscreen_renderer.update_scene(self.data, camera=self._offscreen_camera)
        self._append_motion_ref_ghost(self._offscreen_renderer.scene)
        self._append_motion_ref_visuals(self._offscreen_renderer.scene)
        self._append_grasp_pose_visuals(self._offscreen_renderer.scene)
        frame = np.array(self._offscreen_renderer.render(), dtype=np.uint8, copy=True)
        if bool(getattr(self, "_recording_dual_view", False)):
            secondary_camera = getattr(self, "_recording_secondary_camera", None)
            self._offscreen_renderer.update_scene(
                self.data,
                camera=(GROOT_EGO_CAMERA_NAME if secondary_camera is None else secondary_camera),
            )
            self._append_motion_ref_ghost(self._offscreen_renderer.scene)
            self._append_motion_ref_visuals(self._offscreen_renderer.scene)
            self._append_grasp_pose_visuals(self._offscreen_renderer.scene)
            ego_frame = np.array(
                self._offscreen_renderer.render(),
                dtype=np.uint8,
                copy=True,
            )
            frame = np.concatenate([frame, ego_frame], axis=1)
            frame = self._annotate_dual_view_recording_frame(frame)
        if self.is_recording:
            frame_cropped = frame[: self._frame_size[0], : self._frame_size[1]].copy()
            frame_cropped = self._annotate_recording_frame(frame_cropped)
            capture_dt = 1.0 / float(self.fps)
            while self._recording_next_capture_time <= self._recording_elapsed_sim_time + 1e-9:
                stream_writer = getattr(self, "_recording_stream_writer", None)
                if stream_writer is not None:
                    stream_writer.append_data(frame_cropped)
                else:
                    self._video_buffer.append(frame_cropped)
                self._recording_next_capture_time += capture_dt
        if self.is_recording:
            step_text = str(self._recording_control_steps)
            if self._recording_step_limit is not None:
                step_text = f"{step_text}/{self._recording_step_limit}"
            status_line = ""
            if hasattr(self, "get_runtime_status_line"):
                status_line = self.get_runtime_status_line()
            status_suffix = f" | {status_line}" if status_line else ""
            print(
                f"\r[Offscreen Recording] step {step_text}{status_suffix}",
                end="",
                flush=True,
            )
            self._terminal_status_active = True
        if self.is_recording and self._web_pick_video_should_stop_after_grasp():
            self._finish_web_or_offscreen_recording(
                "Pick grasp verified during web video recording "
                f"after {getattr(self, '_web_pick_video_grasp_done_counter', 0)} hold steps"
            )
            return
        if (
            self.is_recording
            and self._recording_step_limit is not None
            and self._recording_control_steps >= self._recording_step_limit
        ):
            self._finish_web_or_offscreen_recording(
                f"Reached recording step limit ({self._recording_step_limit})"
            )
            return

    def _make_viewer(self):
        if getattr(self.cfg.deploy, "offscreen_video", False):
            self._setup_offscreen_renderer()
            return

        def _key_callback(key):
            #  Keyboard mapping:
            #  ----------------
            #  |   K L ; '    |
            #  |   , . /      |
            #  ----------------
            key_char = chr(key)

            print(key, key_char)

            if key == 27:  # Esc
                self.viewer.close()

            if key_char == " ":
                self.is_pause = not self.is_pause

            if key_char == "w":
                self.cmd[1] += 0.1
            elif key_char == "s":
                self.cmd[1] -= 0.1
            elif key_char == "a":  #
                self.cmd[0] += 0.1
            elif key_char == "d":
                self.cmd[0] -= 0.1
            elif key_char == "e":
                if self.heading_cmd:
                    self.cmd[3] = wrap_to_pi_float(self.cmd[3] + np.pi / 20)
                else:
                    self.cmd[2] += 0.1
            elif key_char == "q":
                if self.heading_cmd:
                    self.cmd[3] = wrap_to_pi_float(self.cmd[3] - np.pi / 20)
                else:
                    self.cmd[2] -= 0.1
            elif key_char == "r":
                self.cmd = np.array(self.cfg.deploy.defcmd)
            elif key == 257:  # Enter
                self.Reset()
                self._ref_pid = -2
            elif key_char == "[":
                self._ref_pid -= 1
            elif key_char == "]":
                self._ref_pid += 1

            elif key == ord("n") or key == ord("N"):
                # Don't call next_task() directly as it's too slow
                # Just set a flag to be processed later
                self._need_next_task = True
                logger.info("Next task requested")
            elif getattr(self, "extra_control_enabled", False):
                gripper_step = float(
                    OmegaConf.select(self.cfg, "deploy.gripper_step", default=0.02)
                )
                if key_char == "o":
                    self.set_gripper_state("open")
                elif key_char == "p":
                    self.set_gripper_state("closed")
                elif key_char == "z":
                    self.adjust_extra_control_target(delta=-gripper_step)
                elif key_char == "x":
                    self.adjust_extra_control_target(delta=gripper_step)
                elif key_char == "c" and self.extra_control_num >= 1:
                    self.adjust_extra_control_target(index=0, delta=-gripper_step)
                elif key_char == "v" and self.extra_control_num >= 1:
                    self.adjust_extra_control_target(index=0, delta=gripper_step)
                elif key_char == "g" and self.extra_control_num >= 2:
                    self.adjust_extra_control_target(index=1, delta=-gripper_step)
                elif key_char == "h" and self.extra_control_num >= 2:
                    self.adjust_extra_control_target(index=1, delta=gripper_step)

            print(self.cmd, self._ref_pid)

        # glfw.set_key_callback(self.viewer.window, _key_callback)
        ...
        self.viewer = mujoco.viewer.launch_passive(
            self.model, self.data, key_callback=_key_callback
        )
        self._apply_front_camera(self.viewer.cam)
        if self.is_recording:
            self._setup_offscreen_renderer()

    # ---- 力矩监控显示 --------------------------------------------------------
    _torque_display_enabled: bool = False
    _torque_display_interval: int = 5  # 每隔 N 个 render_step 更新一次
    _torque_display_counter: int = 0

    def _init_torque_display(self, num_dofs: int, tau_limit: np.ndarray, joint_names=None):
        """初始化独立 matplotlib 窗口，用于实时显示各执行器力矩。

        Args:
            num_dofs:     执行器数量
            tau_limit:    每个关节的力矩上限（ndarray, shape=(num_dofs,)）
            joint_names:  关节名称列表（可选）
        """
        try:
            import matplotlib

            matplotlib.use("TkAgg")  # 若 TkAgg 不可用可改为 Qt5Agg / Agg
            import matplotlib.pyplot as plt
        except Exception as e:
            logger.warning(f"[TorqueDisplay] matplotlib 初始化失败，力矩显示已跳过: {e}")
            return

        self._td_plt = plt
        self._td_num_dofs = num_dofs
        self._td_tau_limit = np.asarray(tau_limit, dtype=np.float32)
        self._td_joint_names = joint_names or [f"DOF[{i}]" for i in range(num_dofs)]

        self._td_max_tau = np.zeros(num_dofs, dtype=np.float32)
        self._td_cur_tau = np.zeros(num_dofs, dtype=np.float32)

        self._td_fig, (self._td_ax_cur, self._td_ax_max) = plt.subplots(
            2, 1, figsize=(max(10, num_dofs * 0.55), 7)
        )
        self._td_fig.suptitle("执行器力矩监控", fontsize=13)

        x = np.arange(num_dofs)
        lim_max = float(self._td_tau_limit.max()) * 1.25

        # 当前力矩（有符号）
        self._td_bars_cur = self._td_ax_cur.bar(
            x, np.zeros(num_dofs), color="steelblue", alpha=0.85
        )
        self._td_ax_cur.axhline(0, color="k", linewidth=0.6)
        self._td_ax_cur.set_ylim(-lim_max, lim_max)
        self._td_ax_cur.set_title("当前力矩 (Nm)", fontsize=11)
        self._td_ax_cur.set_xticks(x)
        self._td_ax_cur.set_xticklabels(self._td_joint_names, rotation=45, ha="right", fontsize=7)
        self._td_ax_cur.set_ylabel("Nm")
        # 画力矩上下限虚线
        for sign in (1, -1):
            self._td_ax_cur.step(
                np.append(x - 0.5, x[-1] + 0.5),
                np.append(sign * self._td_tau_limit, sign * self._td_tau_limit[-1]),
                where="post",
                linestyle="--",
                color="red",
                linewidth=0.8,
                alpha=0.6,
            )

        # 历史最大力矩（绝对值）
        self._td_bars_max = self._td_ax_max.bar(x, np.zeros(num_dofs), color="tomato", alpha=0.85)
        self._td_ax_max.set_ylim(0, lim_max)
        self._td_ax_max.set_title("历史最大力矩 |τ|_max (Nm)", fontsize=11)
        self._td_ax_max.set_xticks(x)
        self._td_ax_max.set_xticklabels(self._td_joint_names, rotation=45, ha="right", fontsize=7)
        self._td_ax_max.set_ylabel("Nm")
        self._td_ax_max.step(
            np.append(x - 0.5, x[-1] + 0.5),
            np.append(self._td_tau_limit, self._td_tau_limit[-1]),
            where="post",
            linestyle="--",
            color="red",
            linewidth=0.8,
            alpha=0.6,
            label="limit",
        )
        self._td_ax_max.legend(fontsize=8)

        # 百分比文字标注（预创建，后续更新文本内容）
        self._td_pct_texts = [
            self._td_ax_max.text(i, 0, "", ha="center", va="bottom", fontsize=6) for i in x
        ]

        plt.tight_layout()
        plt.ion()
        plt.show(block=False)
        self._torque_display_enabled = True
        logger.info("[TorqueDisplay] 力矩显示窗口已初始化")

    def _update_torque_display(self):
        """将 self._td_cur_tau / self._td_max_tau 刷新到 matplotlib 窗口。"""
        if not self._torque_display_enabled:
            return
        self._torque_display_counter += 1
        if self._torque_display_counter % self._torque_display_interval != 0:
            return

        cur = self._td_cur_tau
        maxv = self._td_max_tau
        lim = self._td_tau_limit

        # ---- 当前力矩柱状图 ----
        for bar, val, l in zip(self._td_bars_cur, cur, lim):
            bar.set_height(val)
            ratio = abs(val) / max(l, 1e-6)
            bar.set_color("green" if ratio < 0.80 else "darkorange" if ratio < 0.95 else "red")

        # ---- 历史最大力矩柱状图 ----
        for bar, val, l, txt in zip(self._td_bars_max, maxv, lim, self._td_pct_texts):
            bar.set_height(val)
            ratio = val / max(l, 1e-6)
            bar.set_color("steelblue" if ratio < 0.80 else "darkorange" if ratio < 0.95 else "red")
            txt.set_position((txt.get_position()[0], val + 0.3))
            txt.set_text(f"{ratio * 100:.0f}%")

        self._td_fig.canvas.draw_idle()
        try:
            self._td_plt.pause(0.001)
        except Exception:
            pass

    # -------------------------------------------------------------------------

    def render_step(self, need_next_task=None):
        if need_next_task:
            self._need_next_task = need_next_task
        # Handle next_task request outside of keyboard callback
        if hasattr(self, "_need_next_task") and self._need_next_task:
            logger.info("Processing next_task request...")
            self._need_next_task = False
            self.next_task()
            self._ref_pid = -2

        while self.is_pause:
            time.sleep(0.01)

        if getattr(self.cfg.deploy, "offscreen_video", False):
            if bool(getattr(self, "_recording_pending_setup", False)):
                if not self._activate_pending_web_video_recording():
                    self._update_torque_display()
                    web_ui = getattr(self, "_web_ui", None)
                    if web_ui is not None:
                        try:
                            web_ui.sync()
                        except Exception as exc:
                            logger.exception(f"Disabling web UI after sync failure: {exc}")
                            self._web_ui = None
                    return
            self._render_offscreen_frame()
            self._update_torque_display()
            web_ui = getattr(self, "_web_ui", None)
            if web_ui is not None:
                try:
                    web_ui.sync()
                except Exception as exc:
                    logger.exception(f"Disabling web UI after sync failure: {exc}")
                    self._web_ui = None
            return

        if self.is_render:
            if self.viewer.is_running():
                self._update_dynamic_camera(self.viewer.cam)
                self.viewer.user_scn.ngeom = 0
                self._append_motion_ref_ghost(self.viewer.user_scn)
                self._append_motion_ref_visuals(self.viewer.user_scn)
                self._append_grasp_pose_visuals(self.viewer.user_scn)
                self.viewer.sync()
                status_line = ""
                if hasattr(self, "get_runtime_status_line"):
                    status_line = self.get_runtime_status_line()
                if status_line:
                    print(f"\r[Runtime] {status_line}", end="", flush=True)
                    self._terminal_status_active = True
                if self.is_recording and hasattr(self, "_offscreen_renderer"):
                    self._render_offscreen_frame()

        web_ui = getattr(self, "_web_ui", None)
        if web_ui is not None:
            try:
                web_ui.sync()
            except Exception as exc:
                logger.exception(f"Disabling web UI after sync failure: {exc}")
                self._web_ui = None

                # breakpoint()
            # else:
            #     raise RobotExitException("Mujoco Robot Exit")

        self._update_torque_display()
        ...


class ViewerPlugin:
    # TODO: visualize the motion keypoint in MujocoViewer

    is_recording = False
    fps = 30

    def _make_viewer(self):
        ...
        self.viewer = mujoco_viewer.MujocoViewer(self.model, self.data)
        self.viewer.cam.lookat[:] = np.array([1.20, 0.18, 1.00])
        self.viewer.cam.distance = 1.95
        self.viewer.cam.azimuth = 152
        self.viewer.cam.elevation = -12

        def _key_callback(window, key, scancode, action, mods):
            if action == glfw.PRESS:
                #  Keyboard mapping:
                #  ----------------
                #  |   K L ; '    |
                #  |   , . /      |
                #  ----------------

                if key == glfw.KEY_COMMA:
                    self.cmd[1] += 0.1
                elif key == glfw.KEY_SLASH:
                    self.cmd[1] -= 0.1
                elif key == glfw.KEY_L:  #
                    self.cmd[0] += 0.1
                elif key == glfw.KEY_PERIOD:
                    self.cmd[0] -= 0.1
                elif key == glfw.KEY_K:
                    if self.heading_cmd:
                        self.cmd[3] = wrap_to_pi_float(self.cmd[3] + np.pi / 10)
                    else:
                        self.cmd[2] += 0.1
                elif key == glfw.KEY_SEMICOLON:
                    if self.heading_cmd:
                        self.cmd[3] = wrap_to_pi_float(self.cmd[3] - np.pi / 10)
                    else:
                        self.cmd[2] -= 0.1
                elif key == glfw.KEY_APOSTROPHE:
                    self.cmd = np.array(self.cfg.deploy.defcmd)
                elif key == glfw.KEY_ENTER:
                    # self.Reset()
                    self._ref_pid = -2
                elif key == glfw.KEY_LEFT_BRACKET:
                    self._ref_pid -= 1
                elif key == glfw.KEY_RIGHT_BRACKET:
                    self._ref_pid += 1
                elif key == glfw.KEY_R:
                    # Save video when R key is pressed
                    if (
                        self.is_recording
                        and hasattr(self, "_video_buffer")
                        and len(self._video_buffer) > 0
                    ):
                        logger.info("Saving video on R key press...")
                        model_path: Path = self.cfg.checkpoint
                        model_id = model_path.stem.replace("model_", "ckpt_")
                        video_path: Path = (
                            model_path.parent.parent
                            / "renderings"
                            / model_id
                            / f"video_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
                        )
                        video_path.parent.mkdir(parents=True, exist_ok=True)
                        import imageio

                        imageio.mimsave(
                            video_path,
                            self._video_buffer,
                            fps=self.fps,
                            macro_block_size=self.macro_block_size,
                        )
                        logger.info(f"Video saved to {video_path}")
                    else:
                        logger.warning("No video buffer available for saving")
                elif key >= 320 and key <= 329:
                    # 小键盘的数字 0-9 ,控制 策略切换
                    self._ref_pid = key - 320
                elif key >= 48 and key <= 57:
                    # 0-9 ,控制 策略切换
                    self._ref_pid = key - 48
                else:
                    print("Press key: ", key)

                print(self.cmd, self._ref_pid)
            self.viewer._key_callback(window, key, scancode, action, mods)

        glfw.set_key_callback(self.viewer.window, _key_callback)

        if self.is_recording:
            self._configure_recording_options()
            logger.info("Recording is True")
            viewport = self.viewer.viewport
            self._frame_buffer = np.zeros((viewport.height, viewport.width, 3), dtype=np.uint8)
            self._initialize_recording_state(
                frame_size=(
                    viewport.height // self.macro_block_size * self.macro_block_size,
                    viewport.width // self.macro_block_size * self.macro_block_size,
                )
            )
            if self._recording_step_limit is not None:
                logger.info(
                    f"Viewer recording will auto-save and exit after {self._recording_step_limit} "
                    f"control steps at {self.fps} fps."
                )
            else:
                logger.info("Viewer recording has no step limit and will stop when the task exits.")

    def render_step(self):
        if self.is_render:
            # if self.viewer.is_running():
            if self.viewer.is_alive:
                if self.is_recording:
                    self._recording_control_steps += 1
                self.viewer.render()
                # self.viewer.sync()
                if self.is_recording:
                    mujoco.mjr_readPixels(
                        self._frame_buffer, None, self.viewer.viewport, self.viewer.ctx
                    )
                    frame_cropped = self._frame_buffer[::-1].copy()[
                        : self._frame_size[0], : self._frame_size[1]
                    ]
                    frame_cropped = self._annotate_recording_frame(frame_cropped)
                    self._recording_elapsed_sim_time += float(self.dt)
                    capture_dt = 1.0 / float(self.fps)
                    while (
                        self._recording_next_capture_time <= self._recording_elapsed_sim_time + 1e-9
                    ):
                        self._video_buffer.append(frame_cropped)
                        self._recording_next_capture_time += capture_dt
                    step_text = str(self._recording_control_steps)
                    if self._recording_step_limit is not None:
                        step_text = f"{step_text}/{self._recording_step_limit}"
                        print(
                            f"\r[Viewer Recording] step {step_text}",
                            end="",
                            flush=True,
                        )
                    else:
                        print(
                            f"\r[Viewer Recording] step {step_text}",
                            end="",
                            flush=True,
                        )
                    if self._recording_step_limit is not None:
                        if self._recording_control_steps >= self._recording_step_limit:
                            print("", flush=True)
                            logger.info(
                                f"Reached recording step limit ({self._recording_step_limit}); saving viewer video and exiting."
                            )
                            self.finalize_recording()
                            self._stop_requested = True
                            return
            else:
                if self.is_recording:
                    logger.info("Mujoco: Saving video ...")
                    self.finalize_recording()
