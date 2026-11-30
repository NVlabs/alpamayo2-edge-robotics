# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rendering the frames of a LeRobot dataset that holds camera poses and no frames.

Navigation data can be passed on as a LeRobot v3.0 dataset without its camera: every row holds
the pose its frame is rendered from, and the scenes are the user's. :func:`render_dataset`
renders the frame of every row, as :func:`a2e_robotics_rendering.render.render_episode` does
from a camera pose, and writes the complete dataset: the input, and the camera as the image
feature ``observation.images.front``. README.md describes the input and the output.

The files are read and written with pyarrow, and the frames are encoded with pillow (the
``io`` extra). The LeRobot library is not used: the layout is written here as that library,
version 0.7.0, writes a dataset with an image feature.

The statistics of the frames must be the numbers that library computes. :func:`_quantile`,
:func:`_merge` and the rules of :func:`_frame_statistics` for which frames and which pixels
are read are adapted from ``lerobot/datasets/compute_stats.py`` of LeRobot 0.7.0,
https://github.com/huggingface/lerobot, Copyright 2024 The HuggingFace Inc. team, licensed
under the Apache License, Version 2.0.
"""

from __future__ import annotations

import contextlib
import errno
import io
import json
import multiprocessing
import os
import re
import secrets
import shutil
import stat
import string
import threading
import traceback
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from a2e_robotics_rendering.camera import Camera, load_camera, shipped_cameras
from a2e_robotics_rendering.conventions import TOLERANCE
from a2e_robotics_rendering.poses import NAME, PoseEpisode, PoseFormatError
from a2e_robotics_rendering.render import RenderError, _check_quality, _pillow, render_episode

VERSION = "v3.0"
"""The ``codebase_version`` of the datasets that are read and written."""

CAMERA_POSE = "observation.camera_pose"
"""The feature of the input that holds the camera pose of a row: ``[x, y, z, qx, qy, qz, qw]``,
the world position in metres and the rotation from the camera frame to the world frame."""

FRAMES = "observation.images.front"
"""The image feature of the output that holds the rendered frame of a row."""

SOURCE_EPISODES = "source_episodes.parquet"
"""The file of ``meta`` that names the scene of every episode, and may name the camera."""

_EPISODE_COLUMNS = (
    "episode_index",
    "length",
    "data/chunk_index",
    "data/file_index",
    "dataset_from_index",
    "dataset_to_index",
)
_QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}
_SPILL = "rendered"  # Folder of the frames of each episode until the data files are written.
_MEGABYTE = 1024**2
_LFS_POINTER = b"version https://git-lfs"  # How the pointer in place of a file begins.
_DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"  # As LeRobot has it.
_INDEX = re.compile(r"[0-9]{0,2}d?")  # How data_path may format an index: at a width, or plain.
# The data_path that puts the data files where LeRobot reads them, in the order of their names.
_LAYOUT = re.compile(
    r"data/[^/{}]*\{chunk_index:0[3-9]d?\}[^/{}]*/[^/{}]*\{file_index:0[3-9]d?\}[^/{}]*\.parquet"
)
_SPLIT = re.compile(r"([0-9]+):([0-9]+)")  # The episodes of a split as LeRobot writes them, 0:50.


def _pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow
        import pyarrow.parquet
    except ImportError as error:
        raise ImportError(
            "A LeRobot dataset is read and written with pyarrow: install the io extra from the "
            'rendering folder of this repository, pip install -e "<rendering folder>[io]"'
        ) from error
    return pyarrow, pyarrow.parquet


@dataclass(frozen=True)
class _Source:
    """What is read of the input: its metadata, and the rows of the episodes to render.

    Attributes:
        folder: The dataset folder.
        info: ``meta/info.json``.
        total: Number of episodes of the dataset.
        lengths: Number of rows of each episode to render, in the order of the episodes.
        data: Table of the rows of these episodes, as the data files hold them.
        poses: Their camera poses, float64 of shape (rows, 7).
        episode_files: The files of ``meta/episodes`` that list these episodes, each as its
            path below the dataset folder and the table of its rows for them.
        source: The rows of ``meta/source_episodes.parquet`` for these episodes, in their order.
        scenes: The scene of each episode, as that file names it.
        cameras: The names the dataset gives its camera, each once.
        statistics: The statistics of the features for these episodes. For all episodes
            ``meta/stats.json``, empty when the dataset has none; for the first of them the
            statistics that ``meta/episodes`` holds of each, merged.
        splits: ``splits`` of ``meta/info.json`` for the first episodes of a dataset: its
            ranges of episodes, cut to them. None for all episodes, whose ``splits`` stay
            as they are.
    """

    folder: Path
    info: dict[str, Any]
    total: int
    lengths: list[int]
    data: Any
    poses: np.ndarray
    episode_files: list[tuple[Path, Any]]
    source: Any
    scenes: list[Any]
    cameras: list[Any]
    statistics: dict[str, Any]
    splits: dict[str, str] | None


def _is_lfs_pointer(path: Path) -> bool:
    """Tell whether a file is the pointer that Git LFS leaves in place of a file."""
    try:
        with open(path, "rb") as file:
            return file.read(len(_LFS_POINTER)) == _LFS_POINTER
    except OSError:
        return False


def _refuse_pointer(path: Path, error: BaseException | None = None) -> None:
    """Refuse the pointer that Git LFS leaves in place of a file.

    Raises:
        RenderError: The file is such a pointer.
    """
    if _is_lfs_pointer(path):
        raise RenderError(
            [
                f"{path} is a Git LFS pointer, not the file: fetch the files of the dataset, "
                "for example with git lfs pull in its repository"
            ]
        ) from error


def _table(path: Path) -> Any:
    """Read one parquet file."""
    pyarrow, parquet = _pyarrow()
    try:
        return parquet.read_table(path)
    except (OSError, pyarrow.ArrowException) as error:
        _refuse_pointer(path, error)
        reason = (str(error).splitlines() or [""])[0]
        raise RenderError(
            [f"{path} cannot be read as a parquet file ({reason}): write it as LeRobot does"]
        ) from error


def _tables(folder: Path) -> list[tuple[Path, Any]]:
    """Read the parquet files in the chunk folders of ``folder``, in the order of their names."""
    files = sorted(folder.glob("*/*.parquet"))
    if not files:
        raise RenderError(
            [f"{folder} holds no parquet file in a chunk folder: give a LeRobot {VERSION} dataset"]
        )
    return [(path, _table(path)) for path in files]


def _need_columns(table: Any, where: Path, names: Sequence[str]) -> None:
    missing = [name for name in names if name not in table.column_names]
    if missing:
        raise RenderError(
            [f"{where} lacks the columns {', '.join(missing)}: write it as LeRobot does"]
        )


def _json(path: Path) -> dict[str, Any]:
    """Read a JSON file that holds an object."""
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(content, dict):
            raise ValueError("it holds no object")
    except (OSError, ValueError) as error:
        _refuse_pointer(path, error)
        raise RenderError(
            [f"{path} cannot be read as a JSON object ({error}): write it as LeRobot does"]
        ) from error
    return content


def _leads_out(folder: Path, path: Path) -> bool:
    """Tell whether a path below a dataset folder is somewhere else, where a link leads.

    The files of a snapshot in the Hugging Face cache are links into the folder ``blobs``
    beside ``snapshots``, which holds the files of the dataset: such a link does not leave.
    """
    try:
        home, place = folder.resolve(), path.resolve()
    except (OSError, RuntimeError):
        # Links in a circle lead nowhere: reading the file says so.
        return False
    homes = [home]
    if home.parent.name == "snapshots":
        homes.append(home.parent.parent / "blobs")
    return not any(place == home or home in place.parents for home in homes)


def _refuse_outside(folder: Path, paths: Iterable[Path]) -> None:
    """Refuse a file of a dataset folder that a symbolic link takes from somewhere else.

    Raises:
        RenderError: With the first path that does not lie in the dataset folder.
    """
    for path in paths:
        if _leads_out(folder, path):
            raise RenderError(
                [
                    f"{path} lies outside the dataset folder, where a symbolic link leads: "
                    "see where the link leads, and put the file itself into the dataset "
                    "folder if it is a part of the dataset"
                ]
            )


def _dataset_files(folder: Path) -> list[Path]:
    """The files of a dataset folder that are read or copied."""
    meta = [path for path in sorted((folder / "meta").glob("*")) if path.is_file()]
    listed = sorted(folder.glob("meta/episodes/*/*.parquet"))
    return [*meta, *listed, *sorted(folder.glob("data/*/*.parquet"))]


def _data_path_problem(template: str) -> str | None:
    """What keeps ``data_path`` from naming the data files in a dataset folder, if anything.

    A format string that is read from a file can reach the attributes and the items of the
    values it formats. Only the two indices are taken as fields, each as a whole number, and
    both: without one of them, files of several indices have one path.

    LeRobot reads the data files as this module does: the parquet files in the folders of
    ``data``, in the order of their names. What is written is read there, row for row, when
    the chunk is in the name of the folder and the index of the file in the name of the
    file, each once and filled with zeros to three digits or more. The files are then in
    their order by name, as far as LeRobot's own are, and no two of them have one path.
    """
    try:
        fields = [field[1:] for field in string.Formatter().parse(template) if field[1] is not None]
    except ValueError:
        fields = [("", "", None)]
    indices = all(
        name in ("chunk_index", "file_index") and conversion is None and _INDEX.fullmatch(spec)
        for name, spec, conversion in fields
    )
    if not indices or {name for name, _, _ in fields} != {"chunk_index", "file_index"}:
        return (
            "is not a path with the fields {chunk_index} and {file_index}, each as a whole "
            "number such as {chunk_index:03d}"
        )
    path = template.format(chunk_index=0, file_index=0)
    # A drive, a home folder, a parent folder and a root all lead out of the dataset folder.
    parts = PurePosixPath(path).parts
    if (
        any(mark in path for mark in ("\\", ":", "\0"))
        or path.startswith(("~", "/"))
        or ".." in parts
    ):
        return "leads out of the dataset folder"
    if parts[0] in ("meta", _SPILL):
        return f"names files in {parts[0]}, where other files of the dataset are written"
    if not _LAYOUT.fullmatch(template):
        return (
            "does not name the data files as LeRobot reads them, data/<folder>/<file>.parquet "
            "with {chunk_index:03d} in the name of the folder and {file_index:03d} in the "
            "name of the file"
        )
    return None


def _info(folder: Path) -> dict[str, Any]:
    """Read ``meta/info.json`` and refuse a dataset that is not one to render."""
    path = folder / "meta" / "info.json"
    info = _json(path)
    version = info.get("codebase_version")
    if version != VERSION:
        raise RenderError(
            [
                f"{folder} is a LeRobot dataset of the format {version!r}: convert it to "
                f"{VERSION}, the format that is rendered"
            ]
        )
    features = info.get("features")
    features = features if isinstance(features, dict) else {}
    kinds = {key: value.get("dtype") for key, value in features.items() if isinstance(value, dict)}
    cameras = [key for key, kind in kinds.items() if kind in ("image", "video") or key == FRAMES]
    if cameras:
        raise RenderError(
            [
                f"{folder} already has the camera feature {', '.join(cameras)}: render a "
                "dataset that holds camera poses and no frames"
            ]
        )
    pose = features.get(CAMERA_POSE)
    if not isinstance(pose, dict) or list(pose.get("shape") or []) != [7]:
        raise RenderError(
            [
                f"{folder} has no feature {CAMERA_POSE} of 7 values [x, y, z, qx, qy, qz, qw]: "
                "add the pose that the frame of every row is rendered from"
            ]
        )
    try:
        sized = isinstance(info["data_path"], str)
        sized = sized and info["chunks_size"] >= 1 and info["data_files_size_in_mb"] > 0
    except (LookupError, TypeError):
        sized = False
    if not sized:
        raise RenderError(
            [
                f"{path} must hold data_path, chunks_size and data_files_size_in_mb: write "
                "them as LeRobot does"
            ]
        )
    problem = _data_path_problem(info["data_path"])
    if problem is not None:
        raise RenderError(
            [f"data_path of {path} {problem}: write it as LeRobot does, {_DATA_PATH}"]
        )
    return info


def _read(folder: Path, episodes: int | None) -> _Source:
    """Read the input dataset and check that its files describe the same episodes.

    Args:
        folder: The dataset folder.
        episodes: Number of episodes to render, from the first; all of them by default.

    Raises:
        RenderError: The folder is not a dataset that can be rendered; the sentence says why.
        ImportError: pyarrow is not installed.
    """
    pyarrow, _ = _pyarrow()
    meta = folder / "meta"
    # No file is read through a link that leads out of the dataset folder, and none is
    # copied: a dataset that comes from someone else does not choose what is read.
    _refuse_outside(folder, [meta / "info.json"])
    info = _info(folder)
    _refuse_outside(folder, _dataset_files(folder))
    if _leads_out(folder, folder / info["data_path"].format(chunk_index=0, file_index=0)):
        raise RenderError(
            [
                f"data_path of {meta / 'info.json'} leads out of the dataset folder through a "
                f"symbolic link: write it as LeRobot does, {_DATA_PATH}"
            ]
        )
    listed = _tables(meta / "episodes")
    indices: list[Any] = []
    lengths: list[Any] = []
    for path, table in listed:
        _need_columns(table, path, _EPISODE_COLUMNS)
        indices += table["episode_index"].to_pylist()
        lengths += table["length"].to_pylist()
    counted = all(type(length) is int and length > 0 for length in lengths)
    if indices != list(range(len(indices))) or not counted:
        raise RenderError(
            [
                f"{meta / 'episodes'} must list the episodes 0, 1, 2 and so on in their order, "
                "each with its number of rows: write it as LeRobot does"
            ]
        )
    total = len(indices)
    count = total if episodes is None else episodes
    if count > total:
        raise RenderError(
            [f"{folder} has {total} episodes, not the {count} asked for: ask for {total} at most"]
        )

    try:
        data = pyarrow.concat_tables([table for _, table in _tables(folder / "data")])
    except pyarrow.ArrowException as error:
        raise RenderError(
            [f"The files of {folder / 'data'} differ in their columns: write them alike"]
        ) from error
    _need_columns(data, folder / "data", ("episode_index", CAMERA_POSE))
    expected = np.repeat(np.arange(total), lengths)
    found = np.asarray(data["episode_index"].to_pylist())
    if found.shape != expected.shape or not (found == expected).all():
        raise RenderError(
            [
                f"The rows of {folder / 'data'} are not the rows of the episodes in the order "
                f"and number that {meta / 'episodes'} lists: write both as LeRobot does"
            ]
        )
    lengths = lengths[:count]
    data = data.slice(0, sum(lengths))
    try:
        poses = np.asarray(data[CAMERA_POSE].to_pylist(), dtype=np.float64)
    except (TypeError, ValueError):
        poses = np.empty(0)
    if poses.shape != (data.num_rows, 7):
        raise RenderError(
            [
                f"{CAMERA_POSE} must hold 7 numbers [x, y, z, qx, qy, qz, qw] in every row of "
                f"{folder / 'data'}: write the camera pose of every row"
            ]
        )

    if not (meta / "tasks.parquet").is_file():
        raise RenderError(
            [
                f"{meta / 'tasks.parquet'} is missing: write the tasks of the dataset as "
                "LeRobot does, the rows name them by their index"
            ]
        )
    # The tasks, and whatever else lies in meta, are copied as they are. What is copied is
    # the file itself: a parquet file is read, and no file is a Git LFS pointer.
    for path in sorted(meta.iterdir()):
        if path.is_file() and path.name not in ("info.json", "stats.json", SOURCE_EPISODES):
            if path.suffix == ".parquet":
                _table(path)
            else:
                _refuse_pointer(path)
    path = meta / SOURCE_EPISODES
    if not path.is_file():
        raise RenderError(
            [
                f"{path} is missing: write it with a row for every episode and the columns "
                "episode_index and scene, the path of the scene file below the scene folder"
            ]
        )
    source = _table(path)
    _need_columns(source, path, ("episode_index", "scene"))
    named = source["episode_index"].to_pylist()
    row_of = {index: row for row, index in enumerate(named)}
    if len(row_of) != len(named) or not all(index in row_of for index in range(count)):
        raise RenderError(
            [f"{path} must name every episode in one row: write a row for each episode_index"]
        )
    source = source.take(pyarrow.array([row_of[index] for index in range(count)], pyarrow.int64()))
    cameras = [info["camera"]] if "camera" in info else []
    if "camera" in source.column_names:
        cameras += source["camera"].unique().to_pylist()
    if not all(isinstance(name, str) and name for name in cameras):
        raise RenderError(
            [
                f"{folder} names its camera with an empty value: write the name of the camera "
                f"in every row of the column camera of {path}, or as the key camera of "
                f"{meta / 'info.json'}"
            ]
        )
    cameras = list(dict.fromkeys(cameras))

    statistics = _json(meta / "stats.json") if (meta / "stats.json").is_file() else {}
    held = {name for name in (*data.column_names, *statistics) if name == FRAMES}
    episode_files = []
    for path, table in listed:
        held.update(name for name in table.column_names if f"/{FRAMES}/" in name)
        first = table["episode_index"][0].as_py() if table.num_rows else total
        if first < count:
            episode_files.append((path.relative_to(folder), table.slice(0, count - first)))
    if held:
        raise RenderError(
            [
                f"{folder} already holds {', '.join(sorted(held))}: render a dataset that "
                "holds camera poses and no frames"
            ]
        )
    splits = None
    if count < total:
        splits = _part_splits(meta / "info.json", info, count, total)
        statistics = _part_statistics(folder, statistics, episode_files)
    return _Source(
        folder,
        info,
        total,
        lengths,
        data,
        poses,
        episode_files,
        source,
        source["scene"].to_pylist(),
        cameras,
        statistics,
        splits,
    )


def _camera(source: _Source, given: Camera | None) -> Camera:
    """The camera to render with: the one the dataset names, which a given one must be."""
    named = source.cameras
    if len(named) > 1:
        raise RenderError(
            [
                f"{source.folder} names more than one camera ({', '.join(map(str, named))}): a "
                "dataset is rendered with one camera, so name one in it"
            ]
        )
    if given is None and not named:
        raise RenderError(
            [
                f"{source.folder} does not name its camera: give the camera to render it with, "
                f"one of {', '.join(shipped_cameras())} or a camera file"
            ]
        )
    if given is not None and named and given.name != named[0]:
        raise RenderError(
            [
                f"{source.folder} names the camera {named[0]} and the camera {given.name} was "
                "given: render the dataset with the camera it names"
            ]
        )
    if given is None and named[0] not in shipped_cameras():
        raise RenderError(
            [
                f"{source.folder} names the camera {named[0]!r}, which is not one of the shipped "
                f"cameras ({', '.join(shipped_cameras())}): give the camera file of that camera"
            ]
        )
    camera = load_camera(named[0]) if given is None else given
    if not NAME.fullmatch(camera.name):
        raise RenderError(
            [
                f"The camera name {camera.name!r} cannot be stored with the rendered frames: "
                "name the camera with letters, digits, '.', '_' and '-'"
            ]
        )
    return camera


def _pose_episodes(source: _Source, scenes: Path, camera: Camera) -> list[PoseEpisode]:
    """The episodes to render as pose episodes, after checking that each can be rendered.

    Raises:
        RenderError: With every episode whose camera poses or scene cannot be rendered, and
            every scene file that does not exist.
    """
    problems: list[str] = []
    episodes: list[PoseEpisode] = []
    needed: dict[Any, int] = {}
    start = 0
    for index, (length, scene) in enumerate(zip(source.lengths, source.scenes)):
        poses = source.poses[start : start + length]
        start += length
        positions, rotations = poses[:, :3], poses[:, 3:]
        unit = np.abs(np.linalg.norm(rotations, axis=1) - 1.0) <= TOLERANCE
        wrong = np.flatnonzero(~(np.isfinite(poses).all(axis=1) & unit))
        if len(wrong):
            problems.append(
                f"Episode {index}: {CAMERA_POSE} is not a finite position and a unit quaternion "
                f"[qx, qy, qz, qw] in {len(wrong)} rows, the first of them row {wrong[0]}: "
                "correct the camera poses"
            )
            continue
        try:
            # The pose source camera reads the camera pose only. The body pose and the stop
            # flags that a pose episode must have are a level body at the camera, not stopped.
            episode = PoseEpisode(
                episode_id=str(index),
                scene=scene,
                camera=camera.name,
                frame_index=np.arange(length),
                world_position=positions,
                world_rotation=np.tile([0.0, 0.0, 0.0, 1.0], (length, 1)),
                stop=np.zeros(length, dtype=bool),
                camera_position=positions,
                camera_rotation=rotations,
            )
        except PoseFormatError as error:
            problems += [f"Episode {index}: {problem}" for problem in error.problems]
            continue
        episodes.append(episode)
        needed[scene] = needed.get(scene, 0) + 1
    for scene, count in needed.items():
        path = scenes / scene
        if not path.is_file():
            users = "1 episode" if count == 1 else f"{count} episodes"
            state = "is not a file" if path.exists() else "does not exist"
            problems.append(
                f"The scene file {path} of {users} {state}: give the scene folder that holds it"
            )
    if problems:
        raise RenderError(problems)
    return episodes


def _split(episodes: Sequence[PoseEpisode], parts: int) -> list[list[list[int]]]:
    """Split the episodes among processes, the episodes of a scene together.

    Returns:
        For each process the scenes it renders, each as the indices of its episodes.
    """
    scenes: dict[str, list[int]] = {}
    rows: dict[str, int] = {}
    for index, episode in enumerate(episodes):
        scenes.setdefault(episode.scene, []).append(index)
        rows[episode.scene] = rows.get(episode.scene, 0) + episode.length
    split: list[list[list[int]]] = [[] for _ in range(parts)]
    load = [0] * parts
    # The scene with the most rows first, each to the process with the fewest rows so far.
    for scene in sorted(scenes, key=lambda scene: -rows[scene]):
        part = load.index(min(load))
        split[part].append(scenes[scene])
        load[part] += rows[scene]
    return split


def _quantile(filled: np.ndarray, edges: np.ndarray, target: float) -> float:
    """The value below which ``target`` samples of a histogram lie, within its bin."""
    place = int(np.searchsorted(filled, target))
    if place == 0:
        return float(edges[0])
    if place >= len(filled):
        return float(edges[-1])
    before = filled[place - 1]
    inside = filled[place] - before
    if inside == 0:
        return float(edges[place])
    return float(edges[place] + (target - before) / inside * (edges[place + 1] - edges[place]))


def _frame_statistics(frames: Sequence[bytes]) -> dict[str, list]:
    """Statistics of the frames of one episode, as LeRobot computes them of an image feature.

    They describe each colour channel over a sample of the frames, of which every pixel of a
    grid is read: 100 frames at least, or all, spread evenly, and about 150 pixels along the
    longer side of a frame.

    Args:
        frames: The encoded images of the episode.

    Returns:
        ``min``, ``max``, ``mean``, ``std`` and the quantiles ``q01``, ``q10``, ``q50``,
        ``q90`` and ``q99`` with values in 0 to 1, as nested lists of shape (3, 1, 1), and
        ``count``, the number of frames, as a list of one number.
    """
    image = _pillow()
    count = len(frames)
    sampled = max(min(count, 100), min(int(count**0.75), 10_000))
    pixels = []
    for row in np.round(np.linspace(0, count - 1, sampled)).astype(int).tolist():
        picture = np.array(image.open(io.BytesIO(frames[row])).convert("RGB"), dtype=np.uint8)
        longer = max(picture.shape[:2])
        step = 1 if longer < 300 else int(longer / 150)
        pixels.append(picture[::step, ::step].reshape(-1, 3))
    values = np.concatenate(pixels).astype(np.float64)
    low, high, mean = values.min(axis=0), values.max(axis=0), np.mean(values, axis=0)
    spread = np.sqrt(np.maximum(0, np.mean(values**2, axis=0) - mean**2))
    statistics = {"min": low, "max": high, "mean": mean, "std": spread}
    # Quantiles are read from a histogram of 5000 bins between the least and the largest value.
    edges = [np.linspace(low[k] - 1e-10, high[k] + 1e-10, 5001) for k in range(3)]
    bins = [np.histogram(values[:, k], bins=edges[k])[0].astype(np.float64) for k in range(3)]
    filled = [np.cumsum(samples) for samples in bins]
    for name, part in _QUANTILES.items():
        target = part * len(values)
        statistics[name] = np.array([_quantile(filled[k], edges[k], target) for k in range(3)])
    scaled = {name: (value / 255.0).reshape(3, 1, 1).tolist() for name, value in statistics.items()}
    names = ("min", "max", "mean", "std", "count", *_QUANTILES)
    return {name: [count] if name == "count" else scaled[name] for name in names}


def _merge(parts: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Statistics of several sets of rows from the statistics of each, as LeRobot merges them.

    The mean and the deviation are those of all rows. A quantile is not: it is the least of
    the parts up to the median and the largest of them above it.
    """
    means = np.stack([part["mean"] for part in parts])
    variances = np.stack([part["std"] ** 2 for part in parts])
    counts = np.stack([part["count"] for part in parts])
    total = counts.sum(axis=0)
    while counts.ndim < means.ndim:
        counts = np.expand_dims(counts, axis=-1)
    mean = (means * counts).sum(axis=0) / total
    variance = ((variances + (means - mean) ** 2) * counts).sum(axis=0) / total
    merged = {
        "min": np.min(np.stack([part["min"] for part in parts]), axis=0),
        "max": np.max(np.stack([part["max"] for part in parts]), axis=0),
        "mean": mean,
        "std": np.sqrt(variance),
        "count": total,
    }
    for name in parts[0]:
        if name.startswith("q") and name[1:].isdigit() and all(name in part for part in parts):
            pick = np.min if int(name[1:]) <= 50 else np.max
            merged[name] = pick(np.stack([part[name] for part in parts]), axis=0)
    return merged


def _total(per_episode: Sequence[dict[str, Any]]) -> dict[str, list]:
    """Statistics of a dataset from those of its episodes, merged one episode at a time."""
    total = {name: np.asarray(value) for name, value in per_episode[0].items()}
    for statistics in per_episode[1:]:
        total = _merge([total, {name: np.asarray(value) for name, value in statistics.items()}])
    return {name: value.tolist() for name, value in total.items()}


def _part_splits(path: Path, info: dict[str, Any], count: int, total: int) -> dict[str, str]:
    """The splits of a dataset for its first episodes.

    LeRobot writes ``splits`` of ``meta/info.json`` as a name for each range of episodes,
    ``{"train": "0:50"}``: the episodes from the first number up to the second, which is not
    one of them.

    Args:
        path: ``meta/info.json``.
        info: What it holds.
        count: Number of the first episodes.
        total: Number of episodes of the dataset.

    Returns:
        The ranges cut to these episodes, under their names and in their order, without a
        range that holds none of them. For a dataset that names no split, these episodes as
        ``train``, which is what LeRobot writes of the episodes of a dataset.

    Raises:
        RenderError: ``splits`` is not a name for each range of episodes.
    """
    splits = info.get("splits")
    if splits is None or splits == {}:
        return {"train": f"0:{count}"}
    cut = {}
    for name, episodes in splits.items() if isinstance(splits, dict) else [("", None)]:
        found = _SPLIT.fullmatch(episodes) if isinstance(episodes, str) else None
        if found is None or int(found[1]) > int(found[2]):
            raise RenderError(
                [
                    f"splits of {path} does not name ranges of episodes as LeRobot writes "
                    f'them, such as {{"train": "0:{total}"}}, so it cannot be cut to the first '
                    f"{count} episodes: write it so, or render all episodes"
                ]
            )
        if int(found[1]) < min(int(found[2]), count):
            # A range within these episodes stays as it is written.
            cut[name] = episodes if int(found[2]) <= count else f"{found[1]}:{count}"
    return cut


def _part_statistics(
    folder: Path, statistics: dict[str, Any], episode_files: Sequence[tuple[Path, Any]]
) -> dict[str, Any]:
    """The statistics of the features of the input for the first episodes of a dataset.

    Args:
        folder: The dataset folder.
        statistics: ``meta/stats.json``, which names the features that have statistics.
        episode_files: The rows of ``meta/episodes`` for these episodes, see :class:`_Source`.

    Returns:
        For each feature the statistics that ``meta/episodes`` holds of these episodes, merged.

    Raises:
        RenderError: ``meta/episodes`` does not hold the statistics of a feature.
    """
    pyarrow, _ = _pyarrow()
    episodes = pyarrow.concat_tables([table for _, table in episode_files])
    merged = {}
    for feature in statistics:
        prefix = f"stats/{feature}/"
        kinds = [name[len(prefix) :] for name in episodes.column_names if name.startswith(prefix)]
        if not {"min", "max", "mean", "std", "count"} <= set(kinds):
            raise RenderError(
                [
                    f"{folder / 'meta' / 'episodes'} does not hold the statistics of "
                    f"{feature} for each episode, from which those of a part of the dataset "
                    "are made: render all episodes"
                ]
            )
        values = {kind: episodes[prefix + kind].to_pylist() for kind in kinds}
        merged[feature] = _total(
            [{kind: values[kind][row] for kind in kinds} for row in range(episodes.num_rows)]
        )
    return merged


def _frames_file(folder: Path, index: int) -> Path:
    return folder / _SPILL / f"episode-{index:06d}.parquet"


def _write_frames(path: Path, frames: Sequence[bytes]) -> None:
    """Write the frames of an episode as the image column of a data file, with their statistics.

    The column is a struct of the encoded image and a file name, which is how the datasets
    library stores an image. The statistics are the key ``statistics`` of the file.
    """
    pyarrow, parquet = _pyarrow()
    names = [f"frame-{row:06d}.jpg" for row in range(len(frames))]
    column = pyarrow.StructArray.from_arrays(
        [pyarrow.array(list(frames), pyarrow.binary()), pyarrow.array(names, pyarrow.string())],
        names=["bytes", "path"],
    )
    statistics = json.dumps(_frame_statistics(frames))
    table = pyarrow.table({FRAMES: column}).replace_schema_metadata({"statistics": statistics})
    parquet.write_table(table, path, compression="none")


def _render_part(
    folder: Path,
    scenes: Path,
    groups: Sequence[Sequence[tuple[int, PoseEpisode]]],
    open_renderer: Callable[[Path, Camera, int], Any],
    camera: Camera,
    gpu: int,
    jpeg_quality: int,
) -> None:
    """Render the episodes of some scenes, each scene opened once, into the files of ``folder``.

    Args:
        folder: The folder the dataset is written in.
        scenes: The scene folder.
        groups: For each scene its episodes, each with its index.
        open_renderer: See :func:`render_dataset`.
        camera: The camera of the frames.
        gpu: Index of the GPU that renders.
        jpeg_quality: Quality of the JPEG encoding.
    """
    for group in groups:
        with open_renderer(scenes / group[0][1].scene, camera, gpu) as renderer:
            for index, episode in group:
                rendered = render_episode(episode, renderer, camera, "camera", jpeg_quality)
                _write_frames(_frames_file(folder, index), rendered.frame_jpeg_front)


def _stopped(gpu: int, reason: str) -> RenderError:
    """The error of a process that rendered and stopped for a reason of its own."""
    return RenderError(
        [
            f"The process that rendered on GPU {gpu} stopped with {reason}: see its output "
            "above, and render the dataset again"
        ]
    )


def _end_with_parent() -> None:
    """End this process when the process that started it is gone, however that one ended."""
    multiprocessing.parent_process().join()
    os._exit(1)


def _work(sender: Connection, *part: Any) -> None:
    """Run :func:`_render_part` in a process of its own and send what stopped it, if anything."""
    # Nothing reads what this process renders once the process that started it is gone.
    threading.Thread(target=_end_with_parent, daemon=True).start()
    try:
        _render_part(*part)
    except KeyboardInterrupt as error:
        # An interrupt reaches every process: the one that started this one reports it.
        raise SystemExit(130) from error
    except ImportError as error:
        sender.send(("import", [str(error)]))
        raise SystemExit(2) from error
    except RenderError as error:
        sender.send(("render", error.problems))
        raise SystemExit(1) from error
    except Exception as error:
        traceback.print_exc()
        sender.send(("other", [f"{type(error).__name__}: {error}"]))
        raise SystemExit(1) from error


def _render(
    folder: Path,
    scenes: Path,
    episodes: Sequence[PoseEpisode],
    open_renderer: Callable[[Path, Camera, int], Any],
    camera: Camera,
    gpus: Sequence[int],
    jpeg_quality: int,
) -> None:
    """Render every episode into its file of ``folder``, in one process per GPU.

    Nothing is rendered in this process: a simulator that cannot start ends the process it
    is in, and this one is left to say so and to remove what was written. The first process
    that fails ends the rendering: the others are stopped and its reason is raised.

    Raises:
        RenderError: The renderer left a row without an image or failed, or a process stopped.
        ImportError: A package the rendering needs cannot be imported.
    """
    (folder / _SPILL).mkdir()
    parts = [
        [[(index, episodes[index]) for index in scene] for scene in part]
        for part in _split(episodes, len(gpus))
    ]
    # A started process imports the library anew: it shares no simulator and no GPU state.
    context = multiprocessing.get_context("spawn")
    running: dict[Connection, tuple[Any, int]] = {}
    try:
        for part, gpu in zip(parts, gpus):
            if not part:
                continue
            receiver, sender = context.Pipe(duplex=False)
            process = context.Process(
                target=_work,
                args=(sender, folder, scenes, part, open_renderer, camera, gpu, jpeg_quality),
                daemon=True,
            )
            process.start()
            sender.close()
            running[receiver] = (process, gpu)
        while running:
            # A connection is ready when its process has sent its reason or has ended.
            for receiver in wait(list(running)):
                process, gpu = running.pop(receiver)
                try:
                    kind, problems = receiver.recv()
                except EOFError:
                    kind, problems = "", []
                receiver.close()
                process.join()
                if kind == "import":
                    raise ImportError(problems[0])
                if kind == "render":
                    raise RenderError(problems)
                if kind or process.exitcode:
                    raise _stopped(
                        gpu, problems[0] if problems else f"exit status {process.exitcode}"
                    )
    finally:
        for receiver, (process, _) in running.items():
            process.terminate()
            process.join()
            receiver.close()


def _described(feature: Any) -> dict[str, Any] | None:
    """A feature of ``meta/info.json`` as LeRobot describes it to the datasets library.

    Returns:
        The description of a value or of a vector, and None for any other feature.
    """
    try:
        value = {"dtype": feature["dtype"], "_type": "Value"}
        shape = list(feature["shape"])
    except (LookupError, TypeError):
        return None
    if shape == [1]:
        return value
    return {"feature": value, "length": shape[0], "_type": "List"} if len(shape) == 1 else None


def _data_schema(source: _Source) -> Any:
    """The schema of the data files: the frames, then the columns of the input as they are.

    Its entry ``huggingface`` is the one the datasets library reads the kind of every column
    from: the frames are an image, and every other column is what the entry of the input says,
    or else what LeRobot says of its feature of ``meta/info.json``. A column that neither
    describes is read by its type.
    """
    pyarrow, _ = _pyarrow()
    image = pyarrow.struct([("bytes", pyarrow.binary()), ("path", pyarrow.string())])
    metadata = dict(source.data.schema.metadata or {})
    given: dict[str, Any] = {}
    with contextlib.suppress(LookupError, TypeError, ValueError):
        given = dict(json.loads(metadata[b"huggingface"])["info"]["features"])
    features: dict[str, Any] = {FRAMES: {"_type": "Image"}}
    for name in source.data.column_names:
        described = given.get(name) or _described(source.info["features"].get(name))
        if described is not None:
            features[name] = described
    # The fingerprint of that entry and the entry of pandas describe the table of the input.
    metadata.pop(b"pandas", None)
    metadata[b"huggingface"] = json.dumps({"info": {"features": features}}).encode()
    return pyarrow.schema([pyarrow.field(FRAMES, image), *source.data.schema], metadata=metadata)


def _write_data(source: _Source, folder: Path) -> tuple[list[tuple[int, int]], list[dict]]:
    """Write the data files from the rows of the input and the rendered frames.

    One row group holds one episode. A file is closed before the episode that would take it
    to ``data_files_size_in_mb``, estimated from the size of the file and its rows so far.

    Returns:
        For each episode the chunk and the file its rows are in, and the statistics of its
        frames.
    """
    pyarrow, parquet = _pyarrow()
    info = source.info
    schema = _data_schema(source)
    placed: list[tuple[int, int]] = []
    statistics: list[dict] = []
    chunk = file = rows_in_file = start = 0
    sink = writer = None
    try:
        for index, length in enumerate(source.lengths):
            frames = parquet.read_table(_frames_file(folder, index))
            statistics.append(json.loads(frames.schema.metadata[b"statistics"]))
            if writer is not None:
                size = sink.tell() / _MEGABYTE
                if size + size / rows_in_file * length >= info["data_files_size_in_mb"]:
                    writer.close()
                    sink.close()
                    writer, rows_in_file = None, 0
                    file += 1
                    if file == info["chunks_size"]:
                        chunk, file = chunk + 1, 0
            if writer is None:
                path = folder / info["data_path"].format(chunk_index=chunk, file_index=file)
                path.parent.mkdir(parents=True, exist_ok=True)
                sink = pyarrow.OSFile(str(path), "wb")
                writer = parquet.ParquetWriter(
                    sink, schema, compression="snappy", use_dictionary=True
                )
            rows = source.data.slice(start, length)
            table = pyarrow.Table.from_arrays([frames.column(0), *rows.columns], schema=schema)
            writer.write_table(table, row_group_size=length)
            os.remove(_frames_file(folder, index))
            placed.append((chunk, file))
            rows_in_file += length
            start += length
    finally:
        if writer is not None:
            writer.close()
            sink.close()
    return placed, statistics


def _write_meta(
    source: _Source,
    folder: Path,
    camera: Camera,
    placed: Sequence[tuple[int, int]],
    statistics: Sequence[dict],
) -> None:
    """Write ``meta``: the files of the input, with the frames and the new data files in them."""
    pyarrow, parquet = _pyarrow()
    meta = source.folder / "meta"
    count, rows = len(source.lengths), int(sum(source.lengths))
    whole = count == source.total
    ends = np.cumsum(source.lengths)
    values = {
        "data/chunk_index": [chunk for chunk, _ in placed],
        "data/file_index": [file for _, file in placed],
        "dataset_from_index": (ends - source.lengths).tolist(),
        "dataset_to_index": ends.tolist(),
    }
    nested = pyarrow.list_(pyarrow.list_(pyarrow.list_(pyarrow.float64())))
    first = 0
    for path, table in source.episode_files:
        last = first + table.num_rows
        for name, column in values.items():
            place = table.schema.get_field_index(name)
            kind = table.schema.field(place).type
            table = table.set_column(place, name, pyarrow.array(column[first:last], type=kind))
        # The statistics of the frames stand where those of the first feature do.
        names = table.column_names
        place = next(
            (k for k, name in enumerate(names) if name.startswith(("stats/", "meta/episodes/"))),
            len(names),
        )
        for name in reversed(list(statistics[0])):
            kind = pyarrow.list_(pyarrow.int64()) if name == "count" else nested
            column = pyarrow.array([entry[name] for entry in statistics[first:last]], type=kind)
            table = table.add_column(place, f"stats/{FRAMES}/{name}", column)
        # The datasets library would look for the new columns in its entry of the file; without
        # the entry it reads the kinds of the columns from the file, as of a file LeRobot wrote.
        kept = {key: value for key, value in (table.schema.metadata or {}).items()}
        kept.pop(b"huggingface", None)
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        parquet.write_table(
            table.replace_schema_metadata(kept), folder / path, compression="snappy"
        )
        first = last

    info = dict(source.info)
    shape = [camera.height, camera.width, 3]
    frames = {"dtype": "image", "shape": shape, "names": ["height", "width", "channels"]}
    info["features"] = {FRAMES: frames, **info["features"]}
    info["total_episodes"], info["total_frames"] = count, rows
    if not whole:
        info["splits"] = source.splits
    summary = {FRAMES: _total(statistics), **source.statistics}
    for name, content in (("info.json", info), ("stats.json", summary)):
        with open(folder / "meta" / name, "x", encoding="utf-8") as file:
            json.dump(content, file, indent=4, ensure_ascii=False)
    if not whole:
        parquet.write_table(source.source, folder / "meta" / SOURCE_EPISODES, compression="snappy")
    # Every other file of meta is copied as it is: the tasks, and whatever else is there.
    # A folder is not: LeRobot keeps none there but episodes.
    for path in sorted(meta.iterdir()):
        target = folder / "meta" / path.name
        if path.is_file() and not target.exists():
            shutil.copyfile(path, target)


def _take_place(own: Path, target: Path, out: Path, trial: bool) -> None:
    """Rename the new folder to ``out``, in place of the empty folder that may be there.

    Args:
        own: The new folder beside ``out``.
        target: ``out`` without symbolic links.
        out: The folder as it was named.
        trial: Whether to make the new folder here, empty and with the mode of ``out``.
            Where it takes the place of ``out``, the dataset does when it is complete,
            whatever keeps one folder from taking the place of another, a mount point among
            the reasons. A process whose working folder is ``out`` works in the new one.

    Raises:
        FileExistsError: ``out`` holds something or is no folder.
        RenderError: The new folder cannot take the place of ``out``; the sentence names
            the reason.
    """
    here = False
    try:
        if trial:
            with contextlib.suppress(OSError):
                here = os.path.samefile(os.getcwd(), target)
            own.mkdir()
            # Not every file system keeps a mode.
            with contextlib.suppress(OSError):
                os.chmod(own, stat.S_IMODE(target.stat().st_mode))
        os.rename(own, target)
        if here:
            # The folder this process worked in is gone: its paths are those of the new one.
            os.chdir(target)
    except OSError as error:
        if error.errno in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOTDIR):
            # The folder got something, or became a file, after it was found empty or missing.
            raise FileExistsError(
                f"{out} exists and is not an empty folder: name a folder that does not exist yet"
            ) from error
        reason = "it is a mount point" if os.path.ismount(target) else error.strerror or error
        if trial:
            raise RenderError(
                [
                    f"{out} is an empty folder that the dataset cannot take the place of "
                    f"({reason}): name a folder that does not exist yet, such as one inside it"
                ]
            ) from error
        raise RenderError(
            [
                f"The rendered dataset could not be renamed to {out} ({reason}) and is "
                "removed: render it again, into a folder that does not exist yet"
            ]
        ) from error


def render_dataset(
    dataset: str | Path,
    scenes: str | Path,
    out: str | Path,
    open_renderer: Callable[[Path, Camera, int], Any],
    camera: Camera | None = None,
    episodes: int | None = None,
    gpus: Sequence[int] = (0,),
    jpeg_quality: int = 90,
) -> tuple[int, int]:
    """Render the frames of a LeRobot dataset and write the dataset with them.

    Whatever can be checked without rendering is checked first. For the whole dataset: its
    format and features, that no file of it is read through a link that leads out of its
    folder, that the parquet files it reads or copies and the JSON files it reads can be
    read and no file it copies is a Git LFS pointer, and that ``meta/episodes`` and the
    data files hold the same episodes and rows. For the episodes that are rendered: their
    camera poses, their scenes and scene files, the camera, and with ``episodes`` their
    statistics in ``meta/episodes`` and the ``splits`` of ``meta/info.json``. An empty folder
    is renamed to an ``out`` that is an empty folder, which shows that the dataset can take
    its place. The dataset is written into a new folder beside ``out``, which is renamed to
    ``out`` when it is complete: ``out`` holds the whole dataset or nothing of the call. An
    error, an interrupt among them, removes the new folder; a process that is killed leaves
    it. What is written does not depend on the number of GPUs.

    Args:
        dataset: Folder of the LeRobot v3.0 dataset without frames, see README.md.
        scenes: The scene folder: the ``scene`` of an episode is a path below it.
        out: Folder for the dataset with the frames. It must not exist yet, or be empty, and
            lies apart from ``dataset``.
        open_renderer: Called with the path of a scene file, a camera and the index of a GPU.
            It returns a context manager that gives a renderer, as
            :func:`a2e_robotics_rendering.render.render_episode` takes it:
            :class:`a2e_robotics_rendering.habitat.SceneRenderer` is one. It is sent to the
            processes that render, so it must be a function or a class of a module.
        camera: The camera to render with, for a dataset that names none. A dataset that
            names its camera is rendered with that shipped camera, or with a given camera of
            that name.
        episodes: Number of episodes to render, from the first. The dataset that is written
            then holds these episodes only, and its ``splits`` are those of the dataset cut
            to them. By default all are rendered, and ``splits`` stays as it is.
        gpus: Indices of the GPUs that render, each in a process of its own and none in
            this one: a renderer that ends its process does not end the call. The episodes of
            a scene are rendered by one process. Such a process ends when this one is gone,
            and imports the module ``__main__`` of this one, as ``multiprocessing`` does when
            it starts a process: a script calls this function below
            ``if __name__ == "__main__":``.
        jpeg_quality: Quality of the JPEG encoding, 1 to 100.

    Returns:
        The number of episodes and the number of frames that were rendered.

    Raises:
        RenderError: The folder is not a dataset that can be rendered: of another format,
            with a camera feature, without camera poses, without its tasks, without the scene
            of an episode or its file, or without a camera that is known; its ``data_path``
            does not name files in a dataset folder, or not where LeRobot reads them, a
            link leads out of its folder, a file of it cannot be read or is a Git LFS
            pointer, or its ``splits`` cannot be cut to ``episodes``. Or ``out`` is not
            apart from it, or is an empty folder that the dataset cannot take the place of,
            or the complete dataset could not be renamed to it. Or the renderer left a row
            without an image or failed, or a process that rendered stopped.
        ValueError: No GPU, less than one episode, or a quality outside 1 to 100.
        FileExistsError: ``out`` exists and is not an empty folder, before the rendering or
            after it.
        ImportError: pyarrow or pillow is not installed, or a package the renderer needs.
    """
    _check_quality(jpeg_quality)
    if not gpus or (episodes is not None and episodes < 1):
        raise ValueError("Give at least one GPU, and one episode or more to render")
    _pillow()
    source = _read(Path(dataset), episodes)
    camera = _camera(source, camera)
    posed = _pose_episodes(source, Path(scenes), camera)
    out = Path(out)
    target, given = out.resolve(), Path(dataset).resolve()
    if target == given or given in target.parents or target in given.parents:
        # A dataset written into the folder of its input would be read as a part of it.
        relation = "is" if target == given else "lies in" if given in target.parents else "holds"
        raise RenderError(
            [
                f"{out} {relation} the dataset folder {dataset}: name a folder apart from the "
                "dataset for the dataset with the frames"
            ]
        )
    if os.path.lexists(out) and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(
            f"{out} exists and is not an empty folder: name a folder that does not exist yet"
        )
    made = [folder for folder in (target.parent, *target.parent.parents) if not folder.exists()]
    target.parent.mkdir(parents=True, exist_ok=True)
    own = target.with_name(f"{target.name}.rendering-{secrets.token_hex(4)}")
    try:
        if os.path.lexists(out):
            # Before anything is rendered: the rename of the end, with an empty folder.
            _take_place(own, target, out, trial=True)
        own.mkdir()
        _render(own, Path(scenes), posed, open_renderer, camera, gpus, jpeg_quality)
        placed, statistics = _write_data(source, own)
        _write_meta(source, own, camera, placed, statistics)
        (own / _SPILL).rmdir()
        _take_place(own, target, out, trial=False)
    except BaseException:
        shutil.rmtree(own, ignore_errors=True)
        for folder in made:
            with contextlib.suppress(OSError):
                folder.rmdir()
        raise
    return len(posed), int(sum(source.lengths))
