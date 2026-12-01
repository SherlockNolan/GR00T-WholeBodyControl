"""One inference adapter shared by simulation and real robot camera-frame VLA.

The caller supplies measured FK history and timestamped stereo frames; this
class never invokes the legacy Spatial processor to decode action74 as action62.
"""

import warnings

import numpy as np
import torch

from g1_reference_spatial.history_dataset import WorkhorseNormalizer
from g1_reference_spatial.history_geometry import CONTRACT
from g1_reference_spatial.runtime import (
    CameraHistory,
    WorldChunk,
    load_camera_calibration,
    rtc_prior,
    world_to_legacy_action62,
)


def format_vlm_history(processor, images, language, *, relative_times=None):
    """Use the existing Qwen chat formatter, with explicit time/physical-eye tags."""
    images = np.asarray(images)
    if (
        images.ndim != 5
        or images.shape[1] not in (1, 2)
        or images.shape[2:] != (320, 320, 3)
        or len(images) not in (3, 4)
        or images.dtype != np.uint8
    ):
        raise ValueError("Expected time-major stereo RGB [4,2,320,320,3]")
    if relative_times is None:
        offsets = np.arange(1 - len(images), 1) * CONTRACT.image_period
        relative_times = np.broadcast_to(offsets[:, None], (len(images), images.shape[1]))
    if (
        np.shape(relative_times) != (len(images), images.shape[1])
        or not np.isfinite(relative_times).all()
    ):
        raise ValueError("Need finite per-eye relative capture times")
    if hasattr(processor, "format_workhorse_history"):
        return processor.format_workhorse_history(images, language, relative_times)
    frames, content = [], []
    for i in range(len(images)):
        for eye, name in enumerate(("mono",) if images.shape[1] == 1 else ("left", "right")):
            frame = torch.from_numpy(np.ascontiguousarray(images[i, eye].transpose(2, 0, 1)))
            frames.append(frame)
            content.extend(
                (
                    {"type": "text", "text": f"t={relative_times[i, eye]:.3f}s {name} camera:"},
                    {"type": "image", "image": frame},
                )
            )
    content.append({"type": "text", "text": language})
    conversation = [{"role": "user", "content": content}]
    vlm = processor.processor
    if not getattr(vlm, "chat_template", None) and getattr(vlm.tokenizer, "chat_template", None):
        vlm.chat_template = vlm.tokenizer.chat_template
    text = vlm.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
    return {"vlm_content": {"text": text, "images": frames, "conversation": conversation}}


class G1WorkhorsePolicy:
    def __init__(self, model, processor, normalizer, calibration_path, *, embodiment_id=31):
        _, calibration_hash = load_camera_calibration(calibration_path)
        if not getattr(model.config, "use_g1_workhorse_head", False):
            raise ValueError("A legacy checkpoint cannot use the Workhorse camera adapter")
        if model.config.g1_workhorse_calibration_sha256 != calibration_hash:
            raise ValueError("Model and runtime calibrated camera artifacts differ")
        if not isinstance(normalizer, WorkhorseNormalizer):
            raise TypeError("Use this checkpoint's Workhorse normalization, not legacy stats")
        if model.config.g1_workhorse_normalization_sha256 != normalizer.fingerprint():
            raise ValueError("Model and runtime normalization statistics differ")
        self.model, self.processor, self.normalizer = model, processor, normalizer
        self.embodiment_id = embodiment_id
        self.history = CameraHistory()
        self.committed_chunk = None
        self.last_joint_state_diagnostics = None
        self._warned_joint_state_outlier = False
        self.model.eval()

    @torch.no_grad()
    def predict(self, *, t0, stereo_images, image_times, language, committed_until):
        times = np.asarray(image_times)
        if times.shape != (4, 2) or not np.isfinite(times).all():
            raise ValueError("Need actual capture timestamps for four stereo pairs")
        if abs(times[-1, 0] - t0) > 1e-6 or (np.abs(times[:, 0] - times[:, 1]) > 0.0200001).any():
            raise ValueError("Newest image and stereo clocks are inconsistent")
        wanted = t0 + np.arange(1 - CONTRACT.image_frames, 1) * CONTRACT.image_period
        if self.history.rows:
            wanted = np.maximum(wanted, self.history.rows[0][0])
        if ((times[:, 0] > wanted + 1e-7) | (wanted - times[:, 0] > 0.08)).any():
            raise ValueError("Wrong history cadence or stale/future RGB")
        observed = self.history.observation(t0)
        self.last_joint_state_diagnostics = self.normalizer.joint_state_diagnostics(
            observed["state"][observed["state_valid"]]
        )
        if (
            self.last_joint_state_diagnostics["outlier_state_dimensions"]
            and not self._warned_joint_state_outlier
        ):
            warnings.warn(
                "Measured wrist/finger state is outside the checkpoint's training scale: "
                f"{self.last_joint_state_diagnostics}. Check radians/joint order/calibration. "
                "An old near-constant state normalizer may amplify small sensing errors; "
                "do not replace its statistics without adapting the checkpoint. "
                "Input values are unchanged by this diagnostic.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._warned_joint_state_outlier = True
        features = format_vlm_history(
            self.processor, stereo_images, language, relative_times=times - t0
        )
        features.update(
            state=self.normalizer.normalize("state", observed["state"]),
            state_valid=observed["state_valid"],
            embodiment_id=np.int64(self.embodiment_id),
        )
        previous = rtc_prior(
            self.committed_chunk,
            t0=t0,
            camera_position=observed["anchor_position"],
            camera_quaternion=observed["anchor_quaternion"],
            committed_until=committed_until,
        )
        if previous is not None:
            features["workhorse_rtc_prior"] = self.normalizer.normalize("action", previous[0])
            features["workhorse_rtc_weights"] = previous[1]
        inputs = self.model.collator([features])["inputs"]
        with torch.autocast(
            device_type=self.model.device.type,
            dtype=torch.bfloat16,
            enabled=self.model.device.type == "cuda",
        ):
            output = self.model.get_action(inputs)["action_pred"][0].float().cpu().numpy()
        physical = self.normalizer.denormalize("action", output)
        return WorldChunk.from_action(
            physical,
            observation_time=t0,
            camera_position=observed["anchor_position"],
            camera_quaternion=observed["anchor_quaternion"],
        )

    def commit(self, chunk, now):
        # Only accepted, actually usable references can condition the next query.
        chunk.executable_window(now)
        if self.committed_chunk and chunk.observation_time <= self.committed_chunk.observation_time:
            raise ValueError("Reject an out-of-order asynchronous inference result")
        self.committed_chunk = chunk

    def tracker_window(self, now, *, legacy_anchor_position, legacy_anchor_yaw):
        if self.committed_chunk is None:
            raise ValueError("No admitted VLA reference")
        times, p, q, u = self.committed_chunk.executable_window(now)
        return dict(
            times=times,
            world_key_pos=p,
            world_key_rot_xyzw=q,
            extra_control=u,
            legacy_action62=world_to_legacy_action62(
                p, q, u, legacy_anchor_position, legacy_anchor_yaw
            ),
        )
