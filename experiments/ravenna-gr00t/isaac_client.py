"""Supply the collection's Isaac renderer with current MuJoCo geometry poses."""

import json
import os
import socket
import subprocess
from pathlib import Path

import numpy as np


def export_live_scene(model, data, camera, path):
    from scalegen.tools.export_isaac_replay import _mesh, _visual_geometries

    records = _visual_geometries(model)
    geom_ids = np.array([record["id"] for record in records])
    payload = {}
    for mesh_id in sorted({record["mesh"] for record in records} - {-1}):
        for name, values in _mesh(model, mesh_id).items():
            payload[f"mesh_{mesh_id}_{name}"] = values
    for tex_id in sorted({record["texture"] for record in records} - {-1}):
        start = model.tex_adr[tex_id]
        shape = (model.tex_height[tex_id], model.tex_width[tex_id], model.tex_nchannel[tex_id])
        payload[f"tex_{tex_id}"] = model.tex_data[start : start + np.prod(shape)].reshape(shape)

    moving_bodies = np.zeros(model.nbody, dtype=bool)
    for body in range(1, model.nbody):
        moving_bodies[body] = (
            model.body_jntnum[body] > 0
            or model.body_mocapid[body] >= 0
            or moving_bodies[model.body_parentid[body]]
        )
    dynamic = np.flatnonzero(moving_bodies[model.geom_bodyid[geom_ids]])
    np.savez(
        path,
        **payload,
        metadata_json=json.dumps({
            "geometries": records,
            "fovy_deg": float(model.cam_fovy[camera]),
        }),
        position0=data.geom_xpos[geom_ids].astype(np.float32),
        rotation0=data.geom_xmat[geom_ids].astype(np.float32),
        dynamic=dynamic,
    )
    return geom_ids[dynamic]


class IsaacCameraClient:
    def __init__(self, model, data, camera, resolution, settings):
        self.camera = camera
        self.width, self.height = resolution
        self.output = Path(os.environ["SCALEGEN_ACTIVE_RUN"])
        scene = self.output / "runtime" / "live_scene.npz"
        self.geom_ids = export_live_scene(model, data, camera, scene)
        self.log = settings.get("log", self.output / "logs" / "isaac.log")
        endpoint = settings.get("socket")
        self.resident = endpoint is not None
        self.process = None
        self.ready = False
        self.channel = self.stream = None
        try:
            if self.resident:
                self.channel = socket.socket(socket.AF_UNIX)
                self.channel.settimeout(settings["timeout"])
                self.channel.connect(endpoint)
                header = {"scene": str(scene), "output": str(self.output), "seed": settings["seed"]}
                self.channel.sendall((json.dumps(header) + "\n").encode())
            else:
                self.start_renderer(settings, scene)
            self.channel.settimeout(settings["timeout"])
            self.stream = self.channel.makefile("rb")
            if self.stream.read(1) != b"R":
                raise RuntimeError(f"Isaac Sim stopped during startup. See {self.log}")
            self.ready = True
        except BaseException:
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
            self.close()
            raise

    def start_renderer(self, settings, scene):
        self.channel, child = socket.socketpair()
        with child, self.log.open("w") as log:
            self.process = subprocess.Popen(
                renderer_command(settings["python"], Path(settings["materials"]), settings["device"],
                                 self.width, self.height) + [
                    "--channel",
                    str(child.fileno()),
                    "--scene",
                    str(scene),
                    "--output",
                    str(self.output),
                    "--seed",
                    str(settings["seed"]),
                ],
                cwd=scene.parent,
                env=renderer_environment(self.output / "runtime" / "isaac-data"),
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(child.fileno(),),
            )

    def render(self, data):
        # Row zero is the camera. Both Geometry and camera rotation use
        # MuJoCo's native axes, as in ScaleGen's offline Isaac replay export.
        poses = np.empty((len(self.geom_ids) + 1, 12), dtype="<f8")
        poses[0, :3] = data.cam_xpos[self.camera]
        poses[0, 3:] = data.cam_xmat[self.camera]
        poses[1:, :3] = data.geom_xpos[self.geom_ids]
        poses[1:, 3:] = data.geom_xmat[self.geom_ids]
        try:
            self.channel.sendall(poses.tobytes())
            rgb = self.stream.read(self.width * self.height * 3)
            if len(rgb) != self.width * self.height * 3:
                raise EOFError("incomplete RGB frame")
        except (OSError, EOFError) as exc:
            raise RuntimeError(f"Isaac Sim frame failed ({exc}). See {self.log}") from exc
        return np.frombuffer(rgb, dtype=np.uint8).reshape(self.height, self.width, 3)

    def close(self):
        try:
            if self.resident and self.ready:
                self.channel.settimeout(45)
                self.channel.shutdown(socket.SHUT_WR)
                if self.stream.read(1) != b"D":
                    raise RuntimeError(f"Isaac Sim did not finalize the scene. See {self.log}")
        finally:
            if self.stream is not None:
                self.stream.close()
            if self.channel is not None:
                self.channel.close()
        if self.process is None:
            return
        try:
            self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def renderer_command(python, materials, device, width=640, height=480):
    return [
        str(python), "-u", str(Path(__file__).with_name("isaac_renderer.py")),
        "--materials", str(materials), "--device", str(device),
        "--width", str(width), "--height", str(height),
    ]


def renderer_environment(data_home):
    env = os.environ | {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "PYTHONNOUSERSITE": "1",
        "XDG_DATA_HOME": str(data_home),
    }
    # Kit selects the requested Vulkan device; the policy has its own CUDA mask.
    env.pop("CUDA_VISIBLE_DEVICES", None)
    return env
