# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rendering the frames of pose episodes, and the command line of the library.

Every row of an episode is rendered from one camera pose: the pose the row stores, or the pose
the mount of a camera gives on the row's mount link or body. A rendered episode is the pose
episode with the frame of every row as JPEG and the size of the frames.

:func:`render_episode` and :func:`render_folder` do not use the simulator. They take a
renderer: anything with ``render(camera_position, camera_rotation)`` that returns an RGB frame,
uint8 of shape (height, width, 3), such as :class:`a2e_robotics_rendering.habitat.SceneRenderer`.
Encoding the frames needs pillow (the ``io`` extra).

The command line is :func:`main`, which ``python -m a2e_robotics_rendering`` runs:

``python -m a2e_robotics_rendering validate <folder>`` checks the pose episodes of a folder.
``python -m a2e_robotics_rendering render --episodes <dir> --scenes <dir> --out <dir>`` renders
their frames with the simulator, through that ``SceneRenderer``. Both take a single parquet
file of episodes in place of the folder.
``python -m a2e_robotics_rendering render-lerobot --dataset <dir> --scenes <dir> --out <dir>``
renders the frames of a LeRobot dataset that holds camera poses and no frames, see
:mod:`a2e_robotics_rendering.lerobot_dataset`.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import signal
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from a2e_robotics_rendering.camera import (
    Camera,
    LinkMount,
    camera_pose_from_body,
    camera_pose_from_link,
    load_camera,
    shipped_cameras,
)
from a2e_robotics_rendering.habitat import SceneRenderer
from a2e_robotics_rendering.poses import (
    INDEX_FILE,
    NAME,
    FolderWriter,
    PoseEpisode,
    PoseFormatError,
    check_folder,
    check_parquet,
    read_folder,
    read_parquet,
)

POSE_SOURCES = ("camera", "mount")
"""Where the camera pose of a row comes from: the row itself, or the mount of a camera."""


class RenderError(ValueError):
    """Episodes cannot be rendered as asked, or a row was left without an image.

    ``problems`` lists what was found, one sentence each.
    """

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


def _pillow() -> Any:
    try:
        from PIL import Image
    except ImportError as error:
        raise ImportError(
            "Frames are encoded with pillow: install the io extra from the rendering folder of "
            'this repository, pip install -e "<rendering folder>[io]"'
        ) from error
    return Image


def _check_pose_source(pose_source: str) -> None:
    if pose_source not in POSE_SOURCES:
        raise ValueError(f"The pose source is {' or '.join(POSE_SOURCES)}, not {pose_source!r}")


def _check_quality(jpeg_quality: int) -> None:
    if not 1 <= jpeg_quality <= 100:
        raise ValueError(f"The JPEG quality is a whole number from 1 to 100, not {jpeg_quality!r}")


def camera_poses(
    episode: PoseEpisode, camera: Camera, pose_source: str
) -> tuple[np.ndarray, np.ndarray]:
    """The camera world poses to render the rows of an episode from.

    Args:
        episode: The poses.
        camera: The camera that is rendered. Only its mount is used, and only with the pose
            source ``"mount"``.
        pose_source: ``"camera"`` takes the camera pose the rows store. ``"mount"`` applies the
            mount of ``camera``: to the mount link pose of the rows for a camera on a link, to
            their body pose for a camera on the body.

    Returns:
        Positions of shape (N, 3) in metres and rotations ``[x, y, z, w]`` of shape (N, 4).

    Raises:
        RenderError: The episode does not store the poses this pose source needs.
        ValueError: Unknown pose source.
    """
    _check_pose_source(pose_source)
    if pose_source == "camera":
        if episode.camera_position is None:
            raise RenderError(
                [
                    f"Episode {episode.episode_id} stores no camera pose: the pose source mount "
                    "renders it from the mount of a camera"
                ]
            )
        return episode.camera_position, episode.camera_rotation
    if not isinstance(camera.mount, LinkMount):
        return camera_pose_from_body(camera, episode.world_position, episode.world_rotation)
    if episode.mount_link_position is None:
        raise RenderError(
            [
                f"Episode {episode.episode_id} stores no mount link pose, and camera "
                f"{camera.name} is mounted on the link {camera.mount.link}"
            ]
        )
    return camera_pose_from_link(camera, episode.mount_link_position, episode.mount_link_rotation)


def render_episode(
    episode: PoseEpisode,
    renderer: Any,
    camera: Camera,
    pose_source: str = "camera",
    jpeg_quality: int = 90,
    frames_dir: str | Path | None = None,
) -> PoseEpisode:
    """Render every row of an episode.

    Args:
        episode: The poses.
        renderer: Renders the scene of the episode with ``camera``: its
            ``render(camera_position, camera_rotation)`` returns the frame of a pose.
        camera: The camera of the frames.
        pose_source: ``"camera"`` or ``"mount"``, see :func:`camera_poses`.
        jpeg_quality: Quality of the JPEG encoding, 1 to 100.
        frames_dir: If given, every frame is also written without loss, as
            ``<frames_dir>/<episode_id>/frame_<frame_index>.png`` with the index in at least
            four digits. The folder of the episode must not exist yet.

    Returns:
        The episode with ``frame_jpeg_front``, ``frame_width`` and ``frame_height``. Its
        ``camera`` is the name of ``camera``, and its camera pose is the pose that was rendered.

    Raises:
        RenderError: The episode does not store the poses the pose source needs, or the
            renderer left a row without a frame of the camera's raster.
        ValueError: Unknown pose source, or a quality outside 1 to 100.
        FileExistsError: ``frames_dir`` already has a folder for this episode.
        ImportError: pillow is not installed.
    """
    _check_quality(jpeg_quality)
    image = _pillow()
    positions, rotations = camera_poses(episode, camera, pose_source)
    folder = None
    if frames_dir is not None:
        folder = Path(frames_dir) / episode.episode_id
        folder.mkdir(parents=True)
    frames = []
    for row, index in enumerate(episode.frame_index):
        frame = renderer.render(positions[row], rotations[row])
        raster = (camera.height, camera.width, 3)
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.shape != raster:
            raise RenderError(
                [
                    f"Episode {episode.episode_id}: row {row} was left without an image; the "
                    f"renderer did not return a uint8 frame of shape {raster}"
                ]
            )
        picture = image.fromarray(frame)
        encoded = io.BytesIO()
        picture.save(encoded, format="JPEG", quality=jpeg_quality)
        frames.append(encoded.getvalue())
        if folder is not None:
            picture.save(folder / f"frame_{index:04d}.png")
    return dataclasses.replace(
        episode,
        camera=camera.name,
        camera_position=positions,
        camera_rotation=rotations,
        frame_jpeg_front=frames,
        frame_width=camera.width,
        frame_height=camera.height,
    )


def _obstacles(
    episode: PoseEpisode,
    camera: Camera | None,
    pose_source: str,
    scene_file: Path,
    frames_dir: str | Path | None,
) -> list[str]:
    """What keeps an episode from being rendered, one sentence each."""
    name = episode.episode_id
    if camera is None:
        return [
            f"Episode {name} names the camera {episode.camera}, which is not one of the shipped "
            f"cameras ({', '.join(shipped_cameras())}): give the camera to render it with"
        ]
    found = []
    if not NAME.fullmatch(camera.name):
        found.append(
            f"Episode {name} cannot store the camera name {camera.name!r}: a name is letters, "
            "digits, '.', '_' and '-'"
        )
    try:
        camera_poses(episode, camera, pose_source)
    except RenderError as error:
        found += error.problems
    if not scene_file.is_file():
        found.append(f"Episode {name} needs the scene file {scene_file}, which does not exist")
    if frames_dir is not None and (Path(frames_dir) / name).exists():
        found.append(f"Episode {name} already has frames in {Path(frames_dir) / name}")
    return found


def render_folder(
    episodes: str | Path,
    scenes: str | Path,
    out: str | Path,
    open_renderer: Callable[[Path, Camera], Any],
    camera: Camera | None = None,
    pose_source: str = "camera",
    jpeg_quality: int = 90,
    frames_dir: str | Path | None = None,
) -> tuple[int, int]:
    """Render every episode of a folder into a new folder of the same form.

    Whatever can be checked without rendering is checked first, for all episodes. The episodes
    of one scene are then rendered together, so that the scene is opened once, and each is
    written when it is finished. If rendering stops with an error, ``out`` holds the episodes
    that were finished; as a parquet folder it then has no ``episodes.parquet`` and is not read.

    Args:
        episodes: Folder with the pose episodes, or a single parquet file of them, which is
            rendered into a parquet folder.
        scenes: The scene folder: the ``scene`` of an episode is a path below it.
        out: Folder for the rendered episodes. It must not hold episodes yet.
        open_renderer: Called with the path of a scene file and a camera. It returns a context
            manager that gives a renderer, as :func:`render_episode` takes it:
            :class:`a2e_robotics_rendering.habitat.SceneRenderer` is one.
        camera: The camera to render every episode with. By default each episode is rendered
            with the shipped camera that its ``camera`` field names.
        pose_source: ``"camera"`` or ``"mount"``, see :func:`camera_poses`.
        jpeg_quality: Quality of the JPEG encoding, 1 to 100.
        frames_dir: If given, every frame is also written as PNG, see :func:`render_episode`.

    Returns:
        The number of episodes and the number of frames that were rendered.

    Raises:
        PoseFormatError: An episode of the folder is not valid.
        RenderError: An episode cannot be rendered: its scene file is missing, its camera is
            not shipped and none is given, it does not store the poses the pose source needs,
            or its frames exist already. Or the renderer left a row without an image.
        ValueError: Unknown pose source, or a quality outside 1 to 100.
        FileExistsError: ``out`` already holds episodes.
        ImportError: pillow is not installed, or the episodes are parquet files and pyarrow
            is not installed.
    """
    _check_pose_source(pose_source)
    _check_quality(jpeg_quality)
    _pillow()
    one_file = Path(episodes).is_file()
    source = read_parquet(episodes) if one_file else read_folder(episodes)
    form = "parquet" if one_file or (Path(episodes) / INDEX_FILE).is_file() else "jsonl"
    writer = FolderWriter(out, form)
    shipped = {name: load_camera(name) for name in shipped_cameras()}
    problems: list[str] = []
    groups: dict[tuple[str, Camera | None], list[PoseEpisode]] = {}
    for episode in source:
        used = camera if camera is not None else shipped.get(episode.camera)
        scene_file = Path(scenes) / episode.scene
        problems += _obstacles(episode, used, pose_source, scene_file, frames_dir)
        groups.setdefault((episode.scene, used), []).append(episode)
    if problems:
        raise RenderError(problems)
    frames = 0
    with writer:
        for (scene, used), group in groups.items():
            with open_renderer(Path(scenes) / scene, used) as renderer:
                for episode in group:
                    writer.write(
                        render_episode(
                            episode, renderer, used, pose_source, jpeg_quality, frames_dir
                        )
                    )
                    frames += episode.length
    return len(source), frames


def _quality(text: str) -> int:
    try:
        quality = int(text)
    except ValueError:
        quality = 0
    if not 1 <= quality <= 100:
        raise argparse.ArgumentTypeError("the JPEG quality is a whole number from 1 to 100")
    return quality


def _validate(options: argparse.Namespace) -> int:
    check = check_parquet if options.folder.is_file() else check_folder
    try:
        valid, problems = check(options.folder)
    except ImportError as error:
        print(error, file=sys.stderr)
        return 2
    for problem in problems:
        print(problem)
    print(f"{valid} valid episodes, {len(problems)} problems")
    return 1 if problems else 0


def _render(options: argparse.Namespace) -> int:
    started = time.perf_counter()
    try:
        camera = None if options.camera is None else load_camera(options.camera)
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    try:
        episodes, frames = render_folder(
            options.episodes,
            options.scenes,
            options.out,
            lambda scene, camera: SceneRenderer(scene, camera, gpu=options.gpu),
            camera=camera,
            pose_source=options.pose_source,
            jpeg_quality=options.jpeg_quality,
            frames_dir=options.frames_dir,
        )
    except ImportError as error:
        print(error, file=sys.stderr)
        return 2
    except (PoseFormatError, RenderError) as error:
        for problem in error.problems:
            print(problem, file=sys.stderr)
        return 1
    except FileExistsError as error:
        print(error, file=sys.stderr)
        return 1
    seconds = time.perf_counter() - started
    print(f"Rendered {frames} frames of {episodes} episodes in {seconds:.1f} s")
    return 0


def _count(text: str) -> int:
    try:
        count = int(text)
    except ValueError:
        count = 0
    if count < 1:
        raise argparse.ArgumentTypeError("the number of episodes is a whole number from 1")
    return count


def _gpus(text: str) -> list[int]:
    try:
        gpus = [int(index) for index in text.split(",")]
    except ValueError:
        gpus = [-1]
    if min(gpus) < 0:
        raise argparse.ArgumentTypeError("GPUs are given by their indices, such as 0 or 0,1,2,3")
    return gpus


_STOPPING = tuple(
    getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, name)
)
"""The signals that ask a command to end: an interrupt, a job that is cancelled, a terminal
that closes."""


class _Stopped(BaseException):
    """A signal asked the command to end."""

    def __init__(self, number: int) -> None:
        self.number = number
        super().__init__(number)


def _render_lerobot(options: argparse.Namespace) -> int:
    # Imported here: that module imports this one.
    from a2e_robotics_rendering.lerobot_dataset import render_dataset

    started = time.perf_counter()
    try:
        camera = None if options.camera is None else load_camera(options.camera)
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    # A signal that asks the command to end reaches render_dataset as an error, on which it
    # stops its processes and removes what it wrote. A signal that is ignored, as under nohup,
    # stays ignored. Signals are handled by the main thread only.
    handlers: dict[int, Any] = {}

    def stop(number: int, frame: Any) -> None:
        # The first signal ends the command. A later one must not break off its tidying up.
        for handled in handlers:
            signal.signal(handled, lambda *later: None)
        raise _Stopped(number)

    if threading.current_thread() is threading.main_thread():
        for number in _STOPPING:
            if signal.getsignal(number) not in (signal.SIG_IGN, None):
                handlers[number] = signal.signal(number, stop)
    try:
        episodes, frames = render_dataset(
            options.dataset,
            options.scenes,
            options.out,
            SceneRenderer,
            camera=camera,
            episodes=options.episodes,
            gpus=options.gpus,
            jpeg_quality=options.jpeg_quality,
        )
    except ImportError as error:
        print(error, file=sys.stderr)
        return 2
    except RenderError as error:
        for problem in error.problems:
            print(problem, file=sys.stderr)
        return 1
    except FileExistsError as error:
        print(error, file=sys.stderr)
        return 1
    except _Stopped as stopped:
        # The terminal may be gone.
        with contextlib.suppress(OSError):
            print(
                f"Stopped by {signal.Signals(stopped.number).name} before the dataset was "
                "complete: what was rendered is removed, so render the dataset again",
                file=sys.stderr,
            )
        return 128 + stopped.number
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)
    seconds = time.perf_counter() - started
    print(f"Rendered {frames} frames of {episodes} episodes in {seconds:.1f} s")
    return 0


def main(arguments: Sequence[str] | None = None) -> int:
    """Run a command and return the exit status.

    ``validate``: 0 when every episode of the folder is valid and 1 when there are problems,
    which it prints. ``render``: 0 when every row of every episode has its frame, and 1 when
    the episodes cannot be rendered as asked or a row was left without an image; the reasons go
    to the standard error stream. ``render-lerobot``: 0 when the dataset is written with the
    frame of every row, and 1 when the dataset cannot be rendered as asked, the output folder
    holds something or cannot give way to the dataset, a row was left without an image or a
    process that rendered stopped; the reasons go to the standard error stream. An interrupt,
    SIGTERM or SIGHUP ends it with 128 plus the number of the signal, after it has stopped
    its processes and removed what it wrote. All: 2 when a package the command needs cannot
    be imported (pyarrow for parquet files, pillow and habitat-sim for rendering).
    """
    parser = argparse.ArgumentParser(
        prog="python -m a2e_robotics_rendering",
        description="Tools for pose episodes and for LeRobot datasets without frames.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser(
        "validate", help="check every pose episode of a folder against the format"
    )
    validate.add_argument(
        "folder", type=Path, help="folder with the episode files, or a single parquet file"
    )
    render = commands.add_parser(
        "render", help="render the frames of every pose episode of a folder with the simulator"
    )
    render.add_argument(
        "--episodes",
        type=Path,
        required=True,
        help="folder with the pose episodes, or a single parquet file of them",
    )
    render.add_argument(
        "--scenes",
        type=Path,
        required=True,
        help="scene folder: the scene of an episode is a path below it",
    )
    render.add_argument(
        "--out",
        type=Path,
        required=True,
        help="folder for the rendered episodes; it must not hold episodes yet",
    )
    render.add_argument(
        "--camera",
        help="camera to render with, a shipped name or a camera file "
        "(default: the shipped camera each episode names)",
    )
    render.add_argument(
        "--pose-source",
        choices=POSE_SOURCES,
        default="camera",
        help="camera: render the camera pose the rows store; mount: apply the mount of the "
        "camera to their mount link pose or body pose (default: camera)",
    )
    render.add_argument(
        "--gpu", type=int, default=0, help="index of the GPU that renders (default: 0)"
    )
    render.add_argument(
        "--jpeg-quality",
        type=_quality,
        default=90,
        help="quality of the JPEG frames, 1 to 100 (default: 90)",
    )
    render.add_argument(
        "--frames-dir",
        type=Path,
        help="also write every frame as PNG below this folder, for comparisons",
    )
    lerobot = commands.add_parser(
        "render-lerobot",
        help="render the frames of a LeRobot dataset that holds camera poses and no frames",
    )
    lerobot.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="folder of the LeRobot v3.0 dataset without frames",
    )
    lerobot.add_argument(
        "--scenes",
        type=Path,
        required=True,
        help="scene folder: the scene of an episode is a path below it",
    )
    lerobot.add_argument(
        "--out",
        type=Path,
        required=True,
        help="folder for the dataset with the frames, apart from the dataset; it must not exist "
        "yet, or be empty",
    )
    lerobot.add_argument(
        "--camera",
        help="camera of a dataset that names none, a shipped name or a camera file "
        "(default: the shipped camera the dataset names)",
    )
    lerobot.add_argument(
        "--episodes",
        type=_count,
        metavar="N",
        help="render the first N episodes and write a dataset of them (default: all)",
    )
    lerobot.add_argument(
        "--gpus",
        type=_gpus,
        default=[0],
        metavar="ID[,ID...]",
        help="indices of the GPUs that render, each in a process of its own (default: 0)",
    )
    lerobot.add_argument(
        "--jpeg-quality",
        type=_quality,
        default=90,
        help="quality of the JPEG frames, 1 to 100 (default: 90)",
    )
    options = parser.parse_args(arguments)
    run = {"validate": _validate, "render": _render, "render-lerobot": _render_lerobot}
    return run[options.command](options)
