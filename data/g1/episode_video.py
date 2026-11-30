# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw an episode of the sample data or of a finished G1 run as a three-view video."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import textwrap
import time
import xml.etree.ElementTree as ET
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")

SETUP_MESSAGE = "Use the simulator Python (HABITAT_PYTHON); run data/g1/setup.sh."
try:
    import numpy as np
except ImportError as error:
    raise SystemExit(
        f"{SETUP_MESSAGE} {error.name or 'ImportError'}: {' '.join(str(error).split())}"
    ) from None

PROJECT = Path(__file__).resolve().parents[2]
EVALUATION = PROJECT / "evaluation/VLN-CE"
sys.path[:0] = [str(EVALUATION), str(PROJECT / "rendering")]
SCENE_TO_HABITAT = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
OPTICAL_TO_GL = np.diag([1.0, -1.0, -1.0])
MODEL = EVALUATION / "third_party/sonic/gear_sonic_deploy/g1/g1_29dof.xml"
CAMERA = EVALUATION / "vlnce_eval/configs/cameras/g1_d455.yaml"


def camera_pose(position, rotation):
    """Convert a scene-frame OpenCV camera pose to the rendering library's world frame."""
    import quaternion

    q = quaternion.from_rotation_matrix(SCENE_TO_HABITAT @ rotation @ OPTICAL_TO_GL)
    return SCENE_TO_HABITAT @ position, np.array([q.x, q.y, q.z, q.w])


def scene_file(root, name):
    """Resolve the scene and name the input needed when it is missing."""
    path = root / name
    if not path.is_file():
        raise SystemExit(f"Scene file not found: {path}; set VLNCE_DATA_ROOT or --scenes.")
    return path


def sample_input(args):
    """Read an episode of the sample data, by default walked by SONIC under physics."""
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    import quaternion
    from a2e_robotics_rendering.camera import load_camera
    from vlnce_eval.g1.planner import standing_pose

    for path in [
        args.dataset / "meta/source_episodes.parquet",
        args.dataset / "meta/tasks.parquet",
        *(args.dataset / "data").rglob("*.parquet"),
    ]:
        with path.open("rb") as stream:
            if stream.read(4) != b"PAR1":
                raise SystemExit(f"{path} is not a parquet file; fetch the sample dataset.")
    sources = pq.read_table(args.dataset / "meta/source_episodes.parquet").to_pylist()
    indices = [row["episode_index"] for row in sources]
    if args.episode_index not in indices:
        raise SystemExit(f"Episode not found; valid range: {min(indices)}–{max(indices)}.")
    source = sources[indices.index(args.episode_index)]
    table = (
        ds.dataset(args.dataset / "data", format="parquet")
        .to_table(filter=ds.field("episode_index") == args.episode_index)
        .sort_by("frame_index")
    )
    states = np.asarray(table["observation.state"].to_pylist(), dtype=float)
    cameras = np.asarray(table["observation.camera_pose"].to_pylist(), dtype=float)
    tasks = pq.read_table(args.dataset / "meta/tasks.parquet").to_pydict()
    text = dict(zip(tasks["task_index"], tasks["task"]))[table["task_index"][0].as_py()]
    reference = states[:, :3] @ SCENE_TO_HABITAT
    rotations = quaternion.as_rotation_matrix(quaternion.from_float_array(states[:, [6, 3, 4, 5]]))
    forward = -rotations[:, :, 2] @ SCENE_TO_HABITAT
    headings = np.arctan2(forward[:, 1], forward[:, 0])
    scene = scene_file(args.scenes, source["scene"])
    if args.no_walk:
        qpos = np.stack([standing_pose(p[0], p[1], h) for p, h in zip(reference, headings)])
        floors, positions, rotations = reference[:, 2], cameras[:, :3], cameras[:, 3:]
        fps = 2
    else:
        qpos, floors, mounted = walk(scene, reference, headings, args.sonic_weights)
        qpos, floors = qpos[::2], floors[::2]
        positions, rotations = body_cameras(qpos, floors, mounted)
        fps = 15
    return SimpleNamespace(
        qpos=qpos,
        floors=floors,
        positions=positions,
        rotations=rotations,
        scene=scene,
        camera=load_camera("g1_d455"),
        instruction=text,
        reference=reference,
        goal=reference[-1, :2],
        fps=fps,
    )


def body_cameras(qpos, floors, mounted):
    """Place the head camera from recorded joints and the height of each accepted ground point."""
    states = qpos.copy()
    states[:, 2] += floors
    cameras = [
        camera_pose(p, np.column_stack([-r[:, 1], -r[:, 2], r[:, 0]]))
        for p, r in (mounted.pose(q) for q in states)
    ]
    return tuple(map(np.asarray, zip(*cameras)))


def run_input(args):
    """Read recorded poses and optional goal metadata without advancing a simulator."""
    import quaternion
    from a2e_robotics_rendering.camera import _camera
    from vlnce_eval.g1.kinematics import BodyCamera, MountedCamera
    from vlnce_eval.runner.episode_runner import is_finished
    from vlnce_eval.runner.export_poses import ExportError, read_episode, read_protocol
    from vlnce_eval.runner.read_run import RunReadError, goal_position
    from vlnce_eval.runner.step_poses import link_camera

    protocol = read_protocol(args.run)
    directory = args.run / "episodes" / args.episode
    if not is_finished(directory):
        raise ExportError(f"Episode is not finished: {directory}.")
    camera = _camera(protocol["camera"])
    poses = read_episode(directory, camera.name)
    trajectory = directory / "body_collision.poses.jsonl.gz"
    if trajectory.is_file():
        with gzip.open(trajectory, "rt", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        qpos = np.asarray([row["qpos"] for row in rows])
        floors = np.asarray([row["feet"][1] for row in rows])
        body_camera = BodyCamera.load(CAMERA)
        stock = link_camera(
            camera.name,
            dict(width=camera.width, height=camera.height, hfov=camera.hfov_deg),
            body_camera,
        )
        # Keep the original matrix bits for the same mount; only FK uses BodyCamera.
        if protocol["camera"]["mount"] != stock["mount"]:
            body_camera = replace(
                body_camera,
                link=camera.mount.link,
                position=np.asarray(camera.mount.position),
                rotation=quaternion.as_rotation_matrix(
                    quaternion.from_float_array(np.roll(camera.mount.rotation, 1))
                )
                @ OPTICAL_TO_GL,
            )
        positions, rotations = body_cameras(qpos, floors, MountedCamera(MODEL, body_camera))
        fps = rows[0]["sample_hz"]
        playback = f"Playback: {trajectory.name} at {fps:g} fps (real time)."
    else:
        rows = [json.loads(line) for line in (directory / "steps.jsonl").read_text().splitlines()]
        qpos, floors = np.asarray([row["body_qpos"] for row in rows]), poses.world_position[:, 1]
        positions, rotations, fps = poses.camera_position, poses.camera_rotation, 2
        playback = "Playback: steps.jsonl at 2 fps (recorded steps; real-time timing unavailable)."
    try:
        goal = goal_position(protocol, args.episode)
    except RunReadError:
        goal = None
    scenes = args.scenes or Path(protocol["habitat"]["dataset"]["scenes_dir"])
    return SimpleNamespace(
        qpos=qpos,
        floors=floors,
        positions=positions,
        rotations=rotations,
        scene=scene_file(scenes, poses.scene),
        camera=camera,
        instruction=poses.goal_value,
        reference=None,
        goal=goal,
        fps=fps,
        playback=playback,
    )


def walk(scene, reference, headings, weights):
    """Follow the next eight route points with the published executor, without braking."""
    import habitat_sim
    from vlnce_eval.g1.executor import STEP_M, PhysicsExecutor
    from vlnce_eval.g1.kinematics import BodyCamera, MountedCamera
    from vlnce_eval.g1.physics import SimulatedBody, load_model
    from vlnce_eval.g1.planner import SonicPlanner, yaw_of
    from vlnce_eval.g1.tracker import SonicTracker

    for name in ("planner_sonic.onnx", "model_encoder.onnx", "model_decoder.onnx"):
        if not (weights / name).is_file():
            raise SystemExit(f"SONIC weight missing: {weights / name}; run data/g1/setup.sh.")
    planner = SonicPlanner(weights / "planner_sonic.onnx")
    tracker = SonicTracker(weights / "model_encoder.onnx", weights / "model_decoder.onnx")
    model, mounted = load_model(MODEL), MountedCamera(MODEL, BodyCamera.load(CAMERA))
    settings = habitat_sim.SimulatorConfiguration()
    settings.scene_id, settings.create_renderer = str(scene), False
    agent = habitat_sim.agent.AgentConfiguration()
    agent.sensor_specifications = []
    navigation = habitat_sim.Simulator(habitat_sim.Configuration(settings, [agent]))
    pathfinder = navigation.pathfinder
    navmesh = habitat_sim.NavMeshSettings()
    navmesh.set_defaults()
    navigation.recompute_navmesh(pathfinder, navmesh)
    env = SimpleNamespace(
        position=SCENE_TO_HABITAT @ reference[0],
        episode_over=False,
        pose=SimpleNamespace(x=reference[0, 0], y=reference[0, 1], yaw=headings[0]),
    )

    def place(feet, *camera):
        env.position = np.asarray(feet)
        return {}

    def step(feet, x, y):
        return pathfinder.try_step(feet, np.array([x, feet[1], -y]))

    def feet():
        return env.position.copy()

    env.agent_pose, env.feet = lambda: env.pose, feet
    env.try_step, env.place, env.view = step, place, place
    bodies, states, floors = [], [], []

    def factory(x, y, yaw):
        body = SimulatedBody(planner, tracker, model, x, y, yaw)
        bodies.append(body)
        return body

    executor = PhysicsExecutor(factory, mounted)
    executor.start(env)

    def record(qpos, floor):
        env.pose = SimpleNamespace(x=float(qpos[0]), y=float(qpos[1]), yaw=yaw_of(qpos))
        env.position = np.array([qpos[0], floor, -qpos[1]])
        states.append(qpos.copy())
        floors.append(float(floor))

    record(bodies[0].pose, env.position[1])
    executor.on_gait_frame = lambda frame: record(frame.body_pose, frame.world_position[1])
    cursor = 0
    while cursor < len(reference) - 1 and not executor.fallen:
        pose = env.agent_pose()
        if np.linalg.norm(reference[-1, :2] - [pose.x, pose.y]) <= STEP_M:
            break
        remaining = reference[cursor : cursor + 9, :2] - [pose.x, pose.y]
        cursor += int(np.argmin(np.sum(remaining * remaining, axis=1)))
        indices = np.minimum(np.arange(cursor + 1, cursor + 9), len(reference) - 1)
        delta = reference[indices, :2] - [pose.x, pose.y]
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        local = delta @ np.array([[c, -s], [s, c]])
        angles = (headings[indices] - pose.yaw + np.pi) % (2 * np.pi) - np.pi
        moves = executor.moves(np.column_stack([local, angles]))
        if indices[-1] == len(reference) - 1 and moves:
            _, x, y, _ = moves[-1]
            if math.hypot(x, y) < STEP_M or x < 0:
                moves = []
        if moves:
            for _ in executor.execute(env, moves, 1000):
                pass
        cursor += 1
    navigation.close()
    return np.asarray(states), np.asarray(floors), mounted


def look_at(position, target):
    """The OpenCV camera basis looking at a scene point."""
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    return np.column_stack([right, np.cross(forward, right), forward])


def scene_frames(data, states):
    """Render both scene views using only the rendering library's camera interface."""
    from a2e_robotics_rendering.habitat import SceneRenderer
    from OpenGL import EGL

    camera = replace(data.camera, name="follow", width=640, height=480, hfov_deg=75)
    ground = states[:, :3].copy()
    ground[:, 2] = data.floors
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ground[:, :2], axis=0), axis=1))]
    with (
        SceneRenderer(data.scene, data.camera, gpu=0) as ego_renderer,
        SceneRenderer(data.scene, camera, gpu=0) as renderer,
    ):
        context = (
            EGL.eglGetCurrentDisplay(),
            EGL.eglGetCurrentSurface(EGL.EGL_DRAW),
            EGL.eglGetCurrentSurface(EGL.EGL_READ),
            EGL.eglGetCurrentContext(),
        )
        try:
            for i, qpos in enumerate(states):
                # MuJoCo switches the EGL context between frame pairs.
                EGL.eglMakeCurrent(*context)
                position = np.array(
                    [np.interp(arc[i] - 1.5, arc[: i + 1], v) for v in ground[: i + 1].T]
                )
                w, x, y, z = qpos[3:7]
                yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
                back = ground[i] - position
                if np.linalg.norm(back[:2]) < 1.5 or back @ forward < 1.0:
                    position = ground[i] - 1.5 * forward
                position = position + [0, 0, 1.6]
                rotation = look_at(position, qpos[:3] + [0, 0, 0.05])
                rgb = renderer.render(*camera_pose(position, rotation))
                ego = ego_renderer.render(data.positions[i], data.rotations[i])
                yield ego, rgb, position, rotation
        finally:
            EGL.eglMakeCurrent(*context)


def robot_renderer():
    """Pose the public G1 visual model with a native fixed camera."""
    import mujoco

    root = ET.parse(MODEL).getroot()
    root.find("compiler").set("meshdir", str(MODEL.parent / "meshes"))
    ET.SubElement(
        root.find("worldbody"),
        "camera",
        name="episode",
        fovy=str(math.degrees(2 * math.atan(0.75 * math.tan(math.radians(37.5))))),
    )
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.vis.global_.offwidth, model.vis.global_.offheight = 640, 480
    option = mujoco.MjvOption()
    option.geomgroup[0] = 0
    return model, mujoco.MjData(model), mujoco.Renderer(model, height=480, width=640), option


def render(data, out):
    """Render recorded body and camera poses; this part never advances physics."""
    import imageio_ffmpeg
    import mujoco
    from matplotlib import get_data_path
    from PIL import Image, ImageDraw, ImageFont

    states = data.qpos.copy()
    states[:, 2] += data.floors
    frames = scene_frames(data, states)
    # Draw the first scene frames before MuJoCo creates its renderer: started after it, the
    # third-person view comes out black.
    first = next(frames)
    model, body, renderer, option = robot_renderer()
    font_path = Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
    font, label, small = (ImageFont.truetype(str(font_path), n) for n in (27, 22, 17))
    width = 100
    lines = textwrap.wrap(data.instruction, width=width)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    while any(measure.textlength(line, font=font) > 1236 for line in lines):
        width -= 1
        lines = textwrap.wrap(data.instruction, width=width)
    header = max(88, 54 + 32 * len(lines))
    canvas = Image.new("RGB", (1280, header + 592), "#10141a")
    draw = ImageDraw.Draw(canvas)
    for row, line in enumerate(lines):
        draw.text((22, 39 + row * 32), line, font=font, fill="white")
    for xy, text, face in [
        ((22, 10), "Instruction", small),
        ((14, header + 11), "First person (head camera)", label),
        ((442, header + 11), "Top-down route", label),
        ((868, header + 11), "Third person", label),
    ]:
        draw.text(xy, text, font=face, fill="white")
    legend = "green start" + (" | red goal" if data.goal is not None else "")
    if data.reference is not None:
        legend += " | white reference path"
    for row, text in enumerate(
        [legend, "blue walked | grey to come", "blue/white current position"]
    ):
        draw.text((432, header + 486 + row * 25), text, font=small, fill="white")
    points = [states[:, :2]]
    if data.reference is not None:
        points.append(data.reference[:, :2])
    if data.goal is not None:
        points.append(np.asarray(data.goal).reshape(1, 2))
    points = np.concatenate(points)
    low, high = points.min(axis=0), points.max(axis=0)
    centre, size = (low + high) / 2, max(8.0, float((high - low).max()) + 4)
    route = Image.new("RGB", (416, 416), "#27313e")
    drawing = ImageDraw.Draw(route)

    def project(point):
        return (
            208 + (point[0] - centre[0]) * 416 / size,
            208 - (point[1] - centre[1]) * 416 / size,
        )

    if data.reference is not None:
        drawing.line([project(p) for p in data.reference], fill="white", width=3)
    drawing.line([project(p) for p in states], fill="grey", width=3)
    for point, colour in [(states[0], "lime"), (data.goal, "red")]:
        if point is not None:
            x, y = project(point)
            drawing.ellipse((x - 5, y - 5, x + 5, y + 5), fill=colour)
    writer = imageio_ffmpeg.write_frames(
        str(out),
        canvas.size,
        fps=data.fps,
        codec="libx264",
        macro_block_size=1,
        ffmpeg_log_level="quiet",
        output_params=["-movflags", "+faststart"],
    )
    with closing(frames), closing(renderer), closing(writer):
        writer.send(None)
        camera_id = model.camera("episode").id
        # Leave the generator suspended so Habitat closes after the body renderer.
        for i in range(len(states)):
            ego, background, position, rotation = first if i == 0 else next(frames)
            body.qpos[:] = states[i]
            model.cam_pos[camera_id] = position
            mujoco.mju_mat2Quat(model.cam_quat[camera_id], (rotation @ OPTICAL_TO_GL).ravel())
            mujoco.mj_forward(model, body)
            renderer.update_scene(body, camera="episode", scene_option=option)
            renderer.disable_segmentation_rendering()
            rgb = renderer.render().copy()
            renderer.enable_segmentation_rendering()
            mask = renderer.render()[:, :, 0] >= 0
            composed = background.copy()
            composed[mask] = rgb[mask]
            image = canvas.copy()
            image.paste(Image.fromarray(ego).resize((416, 234)), (4, header + 147))
            image.paste(Image.fromarray(composed).resize((416, 312)), (860, header + 108))
            current = route.copy()
            drawing = ImageDraw.Draw(current)
            drawing.line(
                [project(p) for p in states[: i + 1]] + [project(states[i])],
                fill="#3c8cff",
                width=4,
            )
            x, y = project(states[i])
            drawing.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#3c8cff", outline="white", width=2)
            image.paste(current, (432, header + 56))
            writer.send(np.asarray(image))


def main():
    """Load either input and pass its recorded poses to the same renderer."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--episode-index", type=int, help="Episode of the sample data, by episode_index."
    )
    source.add_argument("--run", type=Path, help="Finished G1 evaluation run directory.")
    parser.add_argument("--episode", help="Episode id under RUN/episodes (requires --run).")
    parser.add_argument(
        "--no-walk", action="store_true", help="Place a standing robot at the recorded poses."
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="The mp4 to write; an existing file is kept."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT / "data/g1/dataset",
        help="The sample dataset (default: data/g1/dataset).",
    )
    root = os.environ.get("VLNCE_DATA_ROOT")
    parser.add_argument(
        "--scenes",
        type=Path,
        default=root and f"{root}/scene_datasets",
        help="Folder of the scenes (default: $VLNCE_DATA_ROOT/scene_datasets).",
    )
    parser.add_argument(
        "--sonic-weights",
        type=Path,
        default=os.environ.get("VLNCE_SONIC_WEIGHTS") or (root and f"{root}/sonic_weights"),
        help="Folder of the SONIC weights (default: $VLNCE_SONIC_WEIGHTS, then "
        "$VLNCE_DATA_ROOT/sonic_weights).",
    )
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"Output already exists: {args.out}; choose another --out.")
    started = time.monotonic()
    if args.run:
        if args.episode is None:
            parser.error("--run requires --episode.")
        from vlnce_eval.runner.export_poses import ExportError

        try:
            data = run_input(args)
        except ExportError as error:
            raise SystemExit(str(error)) from None
    else:
        if args.scenes is None:
            raise SystemExit("Set VLNCE_DATA_ROOT or pass --scenes.")
        if not args.no_walk and args.sonic_weights is None:
            raise SystemExit("Set VLNCE_SONIC_WEIGHTS or pass --sonic-weights.")
        data = sample_input(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    import imageio_ffmpeg

    with NamedTemporaryFile(
        dir=args.out.parent, prefix=f".{args.out.stem}-", suffix=".mp4", delete=False
    ) as temporary:
        staged = Path(temporary.name)
    try:
        render(data, staged)
        written, _ = imageio_ffmpeg.count_frames_and_secs(staged)
        if written != len(data.qpos):
            raise RuntimeError(f"FFmpeg wrote {written} of {len(data.qpos)} frames")
        staged.replace(args.out)
    except (OSError, RuntimeError) as error:
        reason = str(error).partition("\n")[0]
        raise SystemExit(f"The video was not written: {reason}") from None
    finally:
        staged.unlink(missing_ok=True)
    if args.run:
        print(data.playback)
    print(
        f"Saved {args.out}; {len(data.qpos) / data.fps:.2f}s video; "
        f"{time.monotonic() - started:.1f}s wall"
    )


if __name__ == "__main__":
    try:
        main()
    except ImportError as error:
        raise SystemExit(
            f"{SETUP_MESSAGE} {error.name or 'ImportError'}: {' '.join(str(error).split())}"
        ) from None
    except OSError as error:
        raise SystemExit(f"Input/output error: {error}") from None
