"""Render Ravenna's live monocular RGB in the Isaac Sim Python process."""

import argparse
import json
import random
import socket
import time
import traceback
from pathlib import Path

import numpy as np
from scalegen.tools.render_isaac_replay import RenderCaptureError, _scene, _transform


def read_rgb(rep, annotator, args, frame_index):
    for attempt in range(8):
        subframes = 6 if frame_index == 0 and attempt == 0 else 1
        # The USD stage is a visual copy. Its render clock must advance for
        # Replicator dispatch, independently of the MuJoCo control clock.
        rep.orchestrator.step(
            delta_time=1.0 / 60.0,
            pause_timeline=False,
            rt_subframes=subframes,
            wait_for_render=True,
        )
        frame = np.asarray(annotator.get_data())
        if frame.ndim == 3 and frame.shape[:2] == (args.height, args.width) and frame.shape[2] >= 3:
            return frame[:, :, :3]
    raise RenderCaptureError(f"RGB capture for frame {frame_index} returned {frame.shape}")


def render_frames(app, args, connection, stream):
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image

    context = omni.usd.get_context()
    if context.new_stage() is False:
        raise RuntimeError("Isaac Sim could not open a stage for the evaluation scene")
    app.reset_render_settings()
    with np.load(args.scene, allow_pickle=False) as payload:
        geometry = dict(payload)
    info = json.loads(geometry["metadata_json"].item())
    operations, _, camera, camera_op, visual = _scene(
        context.get_stage(), geometry, info, args, random.Random(args.seed), args.scene.parent
    )
    dynamic_ops = [operations[index] for index in geometry["dynamic"]]
    row_count = 1 + len(dynamic_ops)
    del geometry
    product = rep.create.render_product(str(camera.GetPath()), (args.width, args.height))
    annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    annotator.attach(product)
    rep.orchestrator.set_capture_on_play(False)
    timeline = omni.timeline.get_timeline_interface()
    render_seconds = []
    try:
        print(f"Ravenna stage ready on GPU {args.device}", flush=True)
        connection.sendall(b"R")
        frame_size = row_count * 12 * 8
        while request := stream.read(frame_size):
            start = time.perf_counter()
            poses = np.frombuffer(request, dtype="<f8").reshape(row_count, 12)
            camera_op.Set(_transform(poses[0, :3], poses[0, 3:]))
            for op, pose in zip(dynamic_ops, poses[1:], strict=True):
                op.Set(_transform(pose[:3], pose[3:]))
            if not render_seconds:
                timeline.play()
                timeline.commit()
                for _ in range(4):
                    app.update()
            frame = read_rgb(rep, annotator, args, len(render_seconds))
            if frame.dtype != np.uint8:
                raise ValueError(f"Expected uint8 RGB, received {frame.dtype}")
            if not render_seconds:
                Image.fromarray(frame).save(args.output / "runtime" / "first_isaac_rgb.png")
                print(f"Ravenna first RGB on GPU {args.device}", flush=True)
            render_seconds.append(time.perf_counter() - start)
            connection.sendall(frame.tobytes())
    finally:
        if args.listen is not None:
            rep.orchestrator.stop()
            rep.orchestrator.wait_until_complete()
            timeline.stop()
            timeline.commit()
        annotator.detach(product)
        product.destroy()
        if args.listen is not None:
            if context.close_stage() is False:
                raise RuntimeError("Isaac Sim could not close the evaluation stage")
            app.update()

    report = {
        "renderer": "Isaac Sim RTX RealTimePathTracing",
        "scene_profile": args.scene_profile,
        "appearance_seed": args.seed,
        "image_shape": [args.height, args.width, 3],
        "device_index": args.device,
        "dynamic_geometries": len(dynamic_ops),
        "frames": len(render_seconds),
        "render_wall_s": render_seconds,
        "visual_dr": visual,
    }
    (args.output / "metrics" / "renderer.json").write_text(json.dumps(report, indent=2) + "\n")


def serve_scenes(app, args):
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(args.listen))
        listener.listen(1)
        while True:
            connection, _ = listener.accept()
            with connection, connection.makefile("rb") as stream:
                header = stream.readline(8192)
                if not header:
                    continue
                fields = json.loads(header)
                scene = argparse.Namespace(**(vars(args) | {
                    "scene": Path(fields["scene"]),
                    "output": Path(fields["output"]),
                    "seed": int(fields["seed"]),
                }))
                print(f"Ravenna scene {scene.output}", flush=True)
                render_frames(app, scene, connection, stream)
                connection.sendall(b"D")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    endpoints = parser.add_mutually_exclusive_group(required=True)
    endpoints.add_argument("--channel", type=int)
    endpoints.add_argument("--listen", type=Path)
    for name in ("scene", "output"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--materials", type=Path, required=True)
    for name in ("device", "width", "height"):
        parser.add_argument(f"--{name}", type=int, required=True)
    args = parser.parse_args()
    if args.channel is not None and None in (args.scene, args.output, args.seed):
        parser.error("A single scene needs --scene, --output and --seed.")
    args.scene_profile = "ravenna"

    from isaacsim import SimulationApp

    app = SimulationApp({
        "headless": True,
        "hide_ui": True,
        "multi_gpu": False,
        "active_gpu": args.device,
        "physics_gpu": args.device,
        "renderer": "RealTimePathTracing",
        "width": args.width,
        "height": args.height,
        "limit_cpu_threads": 6,
        "extra_args": [
            "--/renderer/multiGpu/autoEnable=false",
            "--/UJITSO/geometry=false",
            "--/exts/isaacsim.core.throttling/enable_async=false",
            "--/app/asyncRendering=false",
            "--/omni/replicator/asyncRendering=false",
        ],
    })
    exit_code = 0
    try:
        if args.listen is not None:
            serve_scenes(app, args)
        else:
            with socket.socket(fileno=args.channel) as connection, connection.makefile("rb") as stream:
                render_frames(app, args, connection, stream)
    except BaseException:
        exit_code = 1
        traceback.print_exc()
        raise
    finally:
        app.close(exit_code=exit_code)


if __name__ == "__main__":
    main()
