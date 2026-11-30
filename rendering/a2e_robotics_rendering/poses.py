# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pose episode format, its validator, and pose episodes in memory and in files.

An episode is a set of episode fields and one row per frame; README.md describes every field.
The format is a draft that is still to be agreed with the providers of pose data. The field
lists below are closed: a file with any other field is refused, which keeps columns that were
not meant for release out of one.

A folder holds episodes in one of two forms with the same field names:

- ``parquet``: ``episodes.parquet`` with the episode fields, one row per episode, and the rows
  of each episode in ``episode_<episode_id>.parquet``. Needs pyarrow (the ``io`` extra).
- ``jsonl``: one ``episode_<episode_id>.jsonl`` per episode: a line with the episode fields,
  then a line per row. Needs nothing beyond the standard library; images are base64 text.

One parquet file can hold many episodes instead (:func:`write_parquet`, :func:`read_parquet`):
a table with a row for each row of each episode, in which the episode fields repeat.

Whatever is read or written is checked with :func:`validate_episode`.
"""

from __future__ import annotations

import base64
import json
import re
from collections import Counter
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from a2e_robotics_rendering.conventions import TOLERANCE
from a2e_robotics_rendering.labels import WAYPOINTS

SCHEMA_VERSION = 1

EPISODE_FIELDS = (
    "schema_version",
    "episode_id",
    "scene",
    "camera",
    "goal_value",
    "goal_source",
    "subset",
    "length",
    "waypoints_frame",
    "frame_width",
    "frame_height",
)
OPTIONAL_EPISODE_FIELDS = ("goal_source", "subset")
REQUIRED_ROW_FIELDS = ("frame_index", "world_position", "world_rotation", "stop")
CAMERA_POSE_FIELDS = ("camera_position", "camera_rotation")
MOUNT_LINK_POSE_FIELDS = ("mount_link_position", "mount_link_rotation")
ROW_FIELDS = (
    *REQUIRED_ROW_FIELDS,
    *CAMERA_POSE_FIELDS,
    *MOUNT_LINK_POSE_FIELDS,
    "waypoints",
    "frame_jpeg_front",
)
RENDERED_FIELDS = ("frame_jpeg_front", "frame_width", "frame_height")
"""What a rendered episode has and a pose episode has not: the frame of every row, and the one
size of the frames, which is an episode field."""

WAYPOINTS_FRAMES = ("body", "camera_heading")
"""The headings explicit waypoints may be measured from."""

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
"""An episode id names a file and a camera name is looked up, so neither can be a path: both
are letters, digits, ``.``, ``_`` and ``-``."""

_NUMBER_FIELDS = {
    "world_position": (3,),
    "world_rotation": (4,),
    "camera_position": (3,),
    "camera_rotation": (4,),
    "mount_link_position": (3,),
    "mount_link_rotation": (4,),
    "waypoints": (WAYPOINTS, 3),
}
_JPEG_START = b"\xff\xd8\xff"


class PoseFormatError(ValueError):
    """An episode or a file does not follow the pose episode format.

    ``problems`` lists everything that was found wrong, one sentence each.
    """

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


def _rows(bad: np.ndarray) -> str:
    """Name the rows a check failed in, counted from 0, the first five of them."""
    rows = np.flatnonzero(bad)
    shown = ", ".join(str(row) for row in rows[:5])
    more = f" and {len(rows) - 5} more" if len(rows) > 5 else ""
    return f"row{'s' if len(rows) > 1 else ''} {shown}{more}"


def _whole_numbers(value: Any) -> np.ndarray | None:
    """``value`` as a one-dimensional int64 array, or ``None`` when it is something else."""
    try:
        array = np.asarray(value)
    except ValueError:
        return None
    return array.astype(np.int64) if array.ndim == 1 and array.dtype.kind in "iu" else None


def _numbers(value: Any) -> np.ndarray | None:
    """``value`` as a float64 array, or ``None`` when it is something else.

    Text and true or false are not numbers here, although numpy would convert them.
    """
    try:
        array = np.asarray(value, dtype=np.float64)
        stored = np.asarray(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return array if stored.dtype.kind in "fiu" else None


def _number_problems(name: str, value: Any, rows: int) -> list[str]:
    shape = _NUMBER_FIELDS[name]
    array = _numbers(value)
    if array is None or array.shape != (rows, *shape):
        return [f"{name} must hold {' x '.join(map(str, shape))} numbers in each of {rows} rows"]
    array = array.reshape(rows, -1)
    finite = np.isfinite(array).all(axis=1)
    if not finite.all():
        return [f"{name} is not finite in {_rows(~finite)}"]
    problems = []
    if name.endswith("_rotation"):
        unit = np.abs(np.linalg.norm(array, axis=1) - 1.0) <= TOLERANCE
        if not unit.all():
            problems.append(f"{name} is not a unit quaternion in {_rows(~unit)}")
    if name == "world_rotation":
        level = (np.abs(array[:, [0, 2]]) <= TOLERANCE).all(axis=1)
        if not level.all():
            problems.append(f"world_rotation is not a level heading in {_rows(~level)}")
    return problems


def _text_problems(episode: PoseEpisode) -> list[str]:
    problems = []
    if not isinstance(episode.episode_id, str) or not NAME.fullmatch(episode.episode_id):
        problems.append(
            "episode_id must be letters, digits, '.', '_' or '-' and start with a letter or digit"
        )
    scene = episode.scene
    # A drive, a URL, a home folder and a parent folder all lead out of the scene folder.
    if (
        not isinstance(scene, str)
        or not PurePosixPath(scene).name
        or any(mark in scene for mark in ("\\", ":"))
        or scene.startswith("~")
        or PurePosixPath(scene).is_absolute()
        or ".." in PurePosixPath(scene).parts
    ):
        problems.append("scene must be the path of the scene file relative to the scene folder")
    if not isinstance(episode.camera, str) or not NAME.fullmatch(episode.camera):
        problems.append("camera must be the name of a camera: letters, digits, '.', '_' or '-'")
    if not isinstance(episode.goal_value, str):
        problems.append("goal_value must be text; it may be empty")
    if not isinstance(episode.goal_source, str):
        problems.append("goal_source must be text; it may be empty")
    if not isinstance(episode.subset, str):
        problems.append("subset must be text; it may be empty")
    if episode.waypoints_frame not in ("", *WAYPOINTS_FRAMES):
        problems.append(f"waypoints_frame must be empty or one of {', '.join(WAYPOINTS_FRAMES)}")
    return problems


def _rendered_problems(episode: PoseEpisode, rows: int) -> list[str]:
    given = [getattr(episode, name) is not None for name in RENDERED_FIELDS]
    if not any(given):
        return []
    if not all(given):
        return [f"{', '.join(RENDERED_FIELDS)} go together"]
    problems = []
    frames = episode.frame_jpeg_front
    if (
        not isinstance(frames, (list, tuple))
        or len(frames) != rows
        or not all(isinstance(frame, bytes) and frame.startswith(_JPEG_START) for frame in frames)
    ):
        problems.append(f"frame_jpeg_front must be {rows} JPEG images, as bytes")
    for name in ("frame_width", "frame_height"):
        size = getattr(episode, name)
        # True and false are whole numbers to Python and are not a size.
        whole = isinstance(size, (int, np.integer)) and not isinstance(size, bool)
        if not whole or size < 1:
            problems.append(f"{name} must be one whole number of pixels for the episode")
    return problems


def validate_episode(episode: PoseEpisode) -> None:
    """Check an episode against the pose episode format.

    Checked: the texts of the episode fields; increasing frame indices from 0 or later; shapes
    and finiteness of every pose; unit rotations; level body rotations; a camera pose or a
    mount link pose; waypoints together with the frame they are measured in; and, for a
    rendered episode, one JPEG image per row and the one size of the frames.

    Raises:
        PoseFormatError: With every problem found.
    """
    problems = _text_problems(episode)
    frame_index = _whole_numbers(episode.frame_index)
    if frame_index is None or not len(frame_index):
        raise PoseFormatError([*problems, "frame_index must be whole numbers, one for each row"])
    rows = len(frame_index)
    if frame_index[0] < 0 or (np.diff(frame_index) <= 0).any():
        problems.append("frame_index must start at 0 or later and increase")
    try:
        stop = np.asarray(episode.stop)
    except ValueError:
        stop = None
    if stop is None or stop.dtype.kind != "b" or stop.shape != (rows,):
        problems.append(f"stop must be true or false in each of {rows} rows")
    for name in _NUMBER_FIELDS:
        value = getattr(episode, name)
        if value is not None:
            problems += _number_problems(name, value, rows)
        elif name in REQUIRED_ROW_FIELDS:
            problems.append(f"{name} is missing")
    given = []
    for pair in (CAMERA_POSE_FIELDS, MOUNT_LINK_POSE_FIELDS):
        given += [getattr(episode, name) is not None for name in pair]
        if given[-1] != given[-2]:
            problems.append(f"{pair[0]} and {pair[1]} go together")
    if not any(given):
        problems.append("Every row needs a camera pose or a mount link pose")
    if (episode.waypoints is None) != (episode.waypoints_frame == ""):
        problems.append("waypoints_frame names the frame of waypoints and is empty without them")
    problems += _rendered_problems(episode, rows)
    if problems:
        raise PoseFormatError(problems)


FORMS = ("parquet", "jsonl")
INDEX_FILE = "episodes.parquet"


@dataclass(eq=False)
class PoseEpisode:
    """One episode: where the body and the camera are in every frame.

    Positions are in the world frame in metres and rotations are unit quaternions
    ``[x, y, z, w]``, as in :mod:`a2e_robotics_rendering.conventions`. An episode is validated when
    it is made, and its columns are then numpy arrays with one entry per row.

    Attributes:
        episode_id: Name of the episode, unique in its folder or file.
        scene: Path of the scene file relative to the user's scene folder.
        camera: Name of the camera the rows are meant for.
        frame_index: Increasing whole numbers, shape (N,).
        world_position: Ground point of the body, shape (N, 3).
        world_rotation: Level heading of the body, shape (N, 4).
        stop: Whether the episode ends at this row, shape (N,).
        goal_value: The instruction; may be empty.
        goal_source: Where the instruction comes from, for data that refer to an instruction
            and do not hold its text; may be empty.
        subset: The part of a collection the episode belongs to, for data that come in
            several parts; may be empty.
        camera_position: World position of the camera to render, shape (N, 3).
        camera_rotation: World rotation of the camera to render, shape (N, 4).
        mount_link_position: World position of the link the camera is fixed to, shape (N, 3).
        mount_link_rotation: Rotation from that link's frame to the world, shape (N, 4).
        waypoints: Explicit labels ``[forward_m, left_m, yaw_rad]``, shape (N, 8, 3).
        waypoints_frame: The heading ``waypoints`` are measured from, ``body`` or
            ``camera_heading``; empty without ``waypoints``.
        frame_jpeg_front: The rendered frames as JPEG bytes, one per row.
        frame_width: Width of every rendered frame in pixels.
        frame_height: Height of every rendered frame in pixels.

    The camera pose or the mount link pose must be given. The last three attributes are set
    only in a rendered episode, whose frames all have one size.

    Raises:
        PoseFormatError: The values do not follow the format.
    """

    episode_id: str
    scene: str
    camera: str
    frame_index: np.ndarray
    world_position: np.ndarray
    world_rotation: np.ndarray
    stop: np.ndarray
    goal_value: str = ""
    goal_source: str = ""
    subset: str = ""
    camera_position: np.ndarray | None = None
    camera_rotation: np.ndarray | None = None
    mount_link_position: np.ndarray | None = None
    mount_link_rotation: np.ndarray | None = None
    waypoints: np.ndarray | None = None
    waypoints_frame: str = ""
    frame_jpeg_front: list[bytes] | None = None
    frame_width: int | None = None
    frame_height: int | None = None

    def __post_init__(self) -> None:
        validate_episode(self)
        for name in ROW_FIELDS:
            value = getattr(self, name)
            if value is None:
                continue
            if name == "frame_jpeg_front":
                value = list(value)
            elif name == "stop":
                value = np.asarray(value, dtype=bool)
            elif name == "frame_index":
                value = np.asarray(value, dtype=np.int64)
            else:
                value = np.asarray(value, dtype=np.float64)
            setattr(self, name, value)
        if self.frame_width is not None:
            self.frame_width, self.frame_height = int(self.frame_width), int(self.frame_height)

    @property
    def length(self) -> int:
        """Number of rows."""
        return len(self.frame_index)


def _header(episode: PoseEpisode) -> dict[str, Any]:
    """The episode fields as they are stored."""
    return {
        "schema_version": SCHEMA_VERSION,
        "episode_id": episode.episode_id,
        "scene": episode.scene,
        "camera": episode.camera,
        "goal_value": episode.goal_value,
        "goal_source": episode.goal_source,
        "subset": episode.subset,
        "length": episode.length,
        "waypoints_frame": episode.waypoints_frame,
        "frame_width": episode.frame_width,
        "frame_height": episode.frame_height,
    }


def _columns(episode: PoseEpisode) -> dict[str, list]:
    """The row fields an episode has, as plain lists with one entry per row."""
    columns = {}
    for name in ROW_FIELDS:
        value = getattr(episode, name)
        if value is not None:
            images = name == "frame_jpeg_front"
            columns[name] = list(value) if images else np.asarray(value).tolist()
    return columns


def _episode_field_problems(names: Collection[str]) -> list[str]:
    """What is wrong with the names of the episode fields a file holds."""
    problems = []
    unknown = sorted(set(names) - set(EPISODE_FIELDS))
    missing = [
        name for name in EPISODE_FIELDS if name not in names and name not in OPTIONAL_EPISODE_FIELDS
    ]
    if unknown:
        problems.append(f"Unknown episode fields: {', '.join(unknown)}")
    if missing:
        problems.append(f"Missing episode fields: {', '.join(missing)}")
    return problems


def _episode(header: dict[str, Any], columns: dict[str, list]) -> PoseEpisode:
    """Make the episode a file holds, refusing any field the format does not have."""
    problems = _episode_field_problems(header)
    if problems:
        raise PoseFormatError(problems)
    unknown = sorted(set(columns) - set(ROW_FIELDS))
    missing = [name for name in REQUIRED_ROW_FIELDS if name not in columns]
    if unknown:
        problems.append(f"Unknown row fields: {', '.join(unknown)}")
    if missing:
        problems.append(f"Missing row fields: {', '.join(missing)}")
    if type(header["schema_version"]) is not int or header["schema_version"] != SCHEMA_VERSION:
        problems.append(f"schema_version must be {SCHEMA_VERSION}")
    if problems:
        raise PoseFormatError(problems)
    columns = dict(columns)
    # Flags may be stored as 0 and 1.
    if all(type(flag) is int and flag in (0, 1) for flag in columns["stop"]):
        columns["stop"] = [bool(flag) for flag in columns["stop"]]
    episode = PoseEpisode(
        episode_id=header["episode_id"],
        scene=header["scene"],
        camera=header["camera"],
        goal_value=header["goal_value"],
        goal_source=header.get("goal_source", ""),
        subset=header.get("subset", ""),
        waypoints_frame=header["waypoints_frame"],
        frame_width=header["frame_width"],
        frame_height=header["frame_height"],
        **columns,
    )
    if type(header["length"]) is not int or header["length"] != episode.length:
        raise PoseFormatError([f"length is {header['length']} for {episode.length} rows"])
    return episode


def write_jsonl(episode: PoseEpisode, path: str | Path) -> None:
    """Write one episode as JSON lines: the episode fields, then one line per row.

    Raises:
        PoseFormatError: The episode is not valid.
        FileExistsError: ``path`` exists.
    """
    validate_episode(episode)
    columns = _columns(episode)
    if "frame_jpeg_front" in columns:
        columns["frame_jpeg_front"] = [
            base64.b64encode(image).decode("ascii") for image in columns["frame_jpeg_front"]
        ]
    records = [_header(episode)]
    records += [dict(zip(columns, values)) for values in zip(*columns.values())]
    with open(path, "x", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path: str | Path) -> PoseEpisode:
    """Read one episode from a JSON-lines file.

    Raises:
        PoseFormatError: The file does not hold a valid episode.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
        # Only the newline ends a record: JSON text may hold the other line separators raw.
        records = [json.loads(line) for line in text.split("\n") if line.strip()]
    except ValueError as error:
        raise PoseFormatError([f"Not JSON lines: {error}"]) from error
    if not records or not all(isinstance(record, dict) for record in records):
        raise PoseFormatError(["Every line must be a JSON object, the first the episode fields"])
    header, rows = records[0], records[1:]
    names = list(rows[0]) if rows else []
    if any(set(row) != set(names) for row in rows):
        raise PoseFormatError(["Every row must have the same fields"])
    columns = {name: [row[name] for row in rows] for name in names}
    if "frame_jpeg_front" in columns:
        try:
            columns["frame_jpeg_front"] = [
                base64.b64decode(image, validate=True) for image in columns["frame_jpeg_front"]
            ]
        except (TypeError, ValueError) as error:
            raise PoseFormatError(["frame_jpeg_front must be base64 text"]) from error
    return _episode(header, columns)


def _pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow
        import pyarrow.parquet
    except ImportError as error:
        raise ImportError(
            "Parquet episodes need pyarrow: install the io extra from the rendering folder of "
            'this repository, pip install -e "<rendering folder>[io]"'
        ) from error
    return pyarrow, pyarrow.parquet


def _arrow_types(pyarrow: Any) -> dict[str, Any]:
    text, whole, vector = pyarrow.string(), pyarrow.int64(), pyarrow.list_(pyarrow.float64())
    return {
        "schema_version": whole,
        "episode_id": text,
        "scene": text,
        "camera": text,
        "goal_value": text,
        "goal_source": text,
        "subset": text,
        "length": whole,
        "waypoints_frame": text,
        "frame_width": whole,
        "frame_height": whole,
        "frame_index": whole,
        "world_position": vector,
        "world_rotation": vector,
        "stop": pyarrow.bool_(),
        "camera_position": vector,
        "camera_rotation": vector,
        "mount_link_position": vector,
        "mount_link_rotation": vector,
        "waypoints": pyarrow.list_(vector),
        "frame_jpeg_front": pyarrow.binary(),
    }


def _arrow_table(pyarrow: Any, columns: dict[str, list]) -> Any:
    """The Arrow table of ``columns``, each with the type of its field."""
    types = _arrow_types(pyarrow)
    arrays = {name: pyarrow.array(values, type=types[name]) for name, values in columns.items()}
    return pyarrow.table(arrays)


def _episode_files(folder: Path) -> list[Path]:
    files = sorted(folder.glob("episode_*.parquet")) + sorted(folder.glob("episode_*.jsonl"))
    return files + [path for path in [folder / INDEX_FILE] if path.is_file()]


_ONE_ID_EACH = "Give at least one episode, each with its own episode_id"


def _known_form(form: str) -> None:
    if form not in FORMS:
        raise ValueError(f"Episodes are written as {' or '.join(FORMS)}, not {form!r}")


def _validate_all(episodes: Sequence[PoseEpisode]) -> None:
    """Check that there is an episode, that their ids differ and that each is valid."""
    if not episodes or len({episode.episode_id for episode in episodes}) != len(episodes):
        raise ValueError(_ONE_ID_EACH)
    for episode in episodes:
        validate_episode(episode)


class FolderWriter:
    """Writes episodes into a folder that holds none yet, one episode at a time.

    For episodes that are made one after the other and are too large to keep, such as rendered
    ones. ``close`` completes the folder: a parquet folder gets its ``episodes.parquet`` only
    then, and is not read without it. Used in a ``with`` statement, the writer closes when the
    block ends without an error.

    Args:
        folder: Where the files go. It is created with the first episode.
        form: ``"parquet"`` or ``"jsonl"``, see the module docstring.

    Raises:
        ValueError: Unknown form.
        FileExistsError: The folder already holds episodes.
        ImportError: ``form`` is ``"parquet"`` and pyarrow is not installed.
    """

    def __init__(self, folder: str | Path, form: str) -> None:
        _known_form(form)
        self._folder = Path(folder)
        if _episode_files(self._folder):
            raise FileExistsError(f"{self._folder} already holds pose episodes")
        self._pyarrow, self._parquet = _pyarrow() if form == "parquet" else (None, None)
        self._headers: list[dict[str, Any]] = []

    def _write_table(self, columns: dict[str, list], name: str) -> None:
        self._parquet.write_table(_arrow_table(self._pyarrow, columns), self._folder / name)

    def write(self, episode: PoseEpisode) -> None:
        """Write one episode into the folder.

        Raises:
            PoseFormatError: The episode is not valid.
            ValueError: An episode with this id was written before.
        """
        validate_episode(episode)
        if any(header["episode_id"] == episode.episode_id for header in self._headers):
            raise ValueError(_ONE_ID_EACH)
        self._folder.mkdir(parents=True, exist_ok=True)
        if self._parquet is None:
            write_jsonl(episode, self._folder / f"episode_{episode.episode_id}.jsonl")
        else:
            self._write_table(_columns(episode), f"episode_{episode.episode_id}.parquet")
        self._headers.append(_header(episode))

    def close(self) -> None:
        """Complete the folder.

        Raises:
            ValueError: No episode was written.
        """
        if not self._headers:
            raise ValueError(_ONE_ID_EACH)
        if self._parquet is not None:
            index = {name: [header[name] for header in self._headers] for name in EPISODE_FIELDS}
            # The index is written last: a folder without it is not read as complete.
            self._write_table(index, INDEX_FILE)

    def __enter__(self) -> FolderWriter:
        return self

    def __exit__(self, error_type: Any, *details: Any) -> None:
        if error_type is None:
            self.close()


def write_folder(episodes: Sequence[PoseEpisode], folder: str | Path, form: str) -> None:
    """Write episodes into a folder that holds none yet, creating it if needed.

    Nothing is written unless every episode is valid.

    Args:
        episodes: At least one episode; their ids differ.
        folder: Where the files go.
        form: ``"parquet"`` or ``"jsonl"``, see the module docstring.

    Raises:
        ValueError: Unknown form, no episode, or two episodes with one id.
        PoseFormatError: An episode is not valid.
        FileExistsError: The folder already holds episodes.
        ImportError: ``form`` is ``"parquet"`` and pyarrow is not installed.
    """
    _known_form(form)
    _validate_all(episodes)
    with FolderWriter(folder, form) as writer:
        for episode in episodes:
            writer.write(episode)


def _parquet_episode(path: Path, header: dict[str, Any]) -> PoseEpisode:
    pyarrow, parquet = _pyarrow()
    try:
        rows = parquet.read_table(path)
    except (OSError, pyarrow.ArrowException) as error:
        raise PoseFormatError([f"Cannot be read: {error}"]) from error
    return _episode(header, {name: rows.column(name).to_pylist() for name in rows.column_names})


def _jsonl_episode(path: Path) -> PoseEpisode:
    try:
        episode = read_jsonl(path)
    except OSError as error:
        raise PoseFormatError([f"Cannot be read: {error}"]) from error
    if path.name != f"episode_{episode.episode_id}.jsonl":
        raise PoseFormatError([f"Holds episode {episode.episode_id}, which the name must carry"])
    return episode


def _attempt(read: Any, *arguments: Any) -> PoseEpisode | PoseFormatError:
    try:
        return read(*arguments)
    except PoseFormatError as error:
        return error


def _scan_parquet(
    folder: Path, files: list[Path]
) -> Iterator[tuple[str, PoseEpisode | PoseFormatError]]:
    pyarrow, parquet = _pyarrow()
    try:
        index = parquet.read_table(folder / INDEX_FILE)
    except (OSError, pyarrow.ArrowException) as error:
        yield INDEX_FILE, PoseFormatError([f"Cannot be read: {error}"])
        return
    problems = _episode_field_problems(index.column_names)
    if problems:
        yield INDEX_FILE, PoseFormatError(problems)
        return
    headers = index.to_pylist()
    ids = [header["episode_id"] for header in headers]
    if not ids or not all(isinstance(name, str) and NAME.fullmatch(name) for name in ids):
        yield INDEX_FILE, PoseFormatError(["Must list at least one episode, each by a valid id"])
        return
    if len(set(ids)) != len(ids):
        yield INDEX_FILE, PoseFormatError(["Lists an episode_id more than once"])
        return
    listed = [folder / f"episode_{name}.parquet" for name in ids]
    for path in sorted(set(files) - set(listed)):
        yield path.name, PoseFormatError([f"Not listed in {INDEX_FILE}"])
    for path, header in zip(listed, headers):
        yield path.name, _attempt(_parquet_episode, path, header)


def _scan(folder: Path) -> Iterator[tuple[str, PoseEpisode | PoseFormatError]]:
    """Each episode of a folder with its file name, or what is wrong with that file."""
    parquet_files = sorted(folder.glob("episode_*.parquet"))
    jsonl_files = sorted(folder.glob("episode_*.jsonl"))
    has_index = (folder / INDEX_FILE).is_file()
    if jsonl_files and (parquet_files or has_index):
        yield str(folder), PoseFormatError(["Holds parquet and JSON-lines episodes; keep one"])
    elif has_index:
        yield from _scan_parquet(folder, parquet_files)
    elif parquet_files:
        yield str(folder), PoseFormatError([f"Holds parquet episodes but no {INDEX_FILE}"])
    elif jsonl_files:
        for path in jsonl_files:
            yield path.name, _attempt(_jsonl_episode, path)
    else:
        yield str(folder), PoseFormatError(["No pose episodes found"])


def read_folder(folder: str | Path) -> list[PoseEpisode]:
    """Read every episode of a folder, in the order of ``episodes.parquet`` or of the names of
    the JSON-lines files.

    Raises:
        PoseFormatError: A file is not valid; the message names it.
        ImportError: The folder holds parquet files and pyarrow is not installed.
    """
    episodes = []
    for name, result in _scan(Path(folder)):
        if isinstance(result, PoseFormatError):
            raise PoseFormatError([f"{name}: {problem}" for problem in result.problems])
        episodes.append(result)
    return episodes


def check_folder(folder: str | Path) -> tuple[int, list[str]]:
    """Validate every episode of a folder.

    Returns:
        The number of valid episodes, and one line for each problem. A line starts with the name
        of the file the problem is in, or with the folder when it concerns the folder.

    Raises:
        ImportError: The folder holds parquet files and pyarrow is not installed.
    """
    valid, problems = 0, []
    for name, result in _scan(Path(folder)):
        if isinstance(result, PoseFormatError):
            problems += [f"{name}: {problem}" for problem in result.problems]
        else:
            valid += 1
    return valid, problems


def convert_folder(source: str | Path, destination: str | Path, form: str) -> None:
    """Read the episodes of ``source`` and write them into ``destination`` as ``form``.

    Raises what :func:`read_folder` and :func:`write_folder` raise.
    """
    write_folder(read_folder(source), destination, form)


def write_parquet(episodes: Sequence[PoseEpisode], path: str | Path) -> None:
    """Write episodes into one parquet file: a table with a row for each row of each episode.

    The columns are the episode fields, which repeat in every row of an episode, and the row
    fields that at least one episode has; the rows of an episode without such a field hold
    null there. The episodes follow each other in the order given. Nothing is written unless
    every episode is valid, and the whole table is held in memory.

    Raises:
        ValueError: No episode, or two episodes with one id.
        PoseFormatError: An episode is not valid.
        FileExistsError: ``path`` exists.
        ImportError: pyarrow is not installed.
    """
    _validate_all(episodes)
    pyarrow, parquet = _pyarrow()
    given = [
        name
        for name in ROW_FIELDS
        if any(getattr(episode, name) is not None for episode in episodes)
    ]
    columns: dict[str, list] = {name: [] for name in (*EPISODE_FIELDS, *given)}
    for episode in episodes:
        rows = {name: [value] * episode.length for name, value in _header(episode).items()}
        rows.update(_columns(episode))
        for name, values in columns.items():
            values += rows.get(name, [None] * episode.length)
    table = _arrow_table(pyarrow, columns)
    with open(path, "xb") as file:
        # The episode fields repeat and are stored once per value; poses rarely repeat.
        parquet.write_table(table, file, compression="zstd", use_dictionary=list(EPISODE_FIELDS))


def _file_episode(rows: Any) -> PoseEpisode:
    """The episode in the rows that one episode id has in a single parquet file."""
    columns = dict(zip(rows.column_names, rows.columns))
    header, differing = {}, []
    for name in EPISODE_FIELDS:
        if name not in columns:
            header[name] = ""
            continue
        column = columns.pop(name)
        header[name] = column[0].as_py()
        # The rows are all equal when the column equals itself one row on; only otherwise are
        # their values looked at.
        if not column.slice(1).equals(column.slice(0, rows.num_rows - 1)):
            first, *rest = column.to_pylist()
            # NaN in every row is one value, which the validator refuses, although NaN != NaN.
            if any(value != first and (value == value or first == first) for value in rest):
                differing.append(name)
    if differing:
        raise PoseFormatError(
            [f"Episode fields that differ between its rows: {', '.join(differing)}"]
        )
    # An optional column that is null in every row of the episode is one it does not have.
    columns = {
        name: column.to_pylist()
        for name, column in columns.items()
        if column.null_count < rows.num_rows
    }
    return _episode(header, columns)


def _file_episodes(path: Path) -> tuple[list[PoseEpisode], list[str]]:
    """The valid episodes of a single parquet file, and one line for each problem."""
    pyarrow, parquet = _pyarrow()
    try:
        # Opened as one file: read_table would take a folder for a dataset.
        table = parquet.ParquetFile(path).read()
    except (OSError, pyarrow.ArrowException) as error:
        return [], [f"{path.name}: Cannot be read as a parquet file: {error}"]
    names = table.column_names
    repeated = sorted(name for name, count in Counter(names).items() if count > 1)
    if repeated:
        return [], [f"{path.name}: Columns named more than once: {', '.join(repeated)}"]
    unknown = sorted(set(names) - set(EPISODE_FIELDS) - set(ROW_FIELDS))
    missing = [
        name
        for name in (*EPISODE_FIELDS, *REQUIRED_ROW_FIELDS)
        if name not in names and name not in OPTIONAL_EPISODE_FIELDS
    ]
    ids = [] if missing else table.column("episode_id").to_pylist()
    problems = []
    if unknown:
        problems.append(f"Unknown columns: {', '.join(unknown)}")
    if missing:
        problems.append(f"Missing columns: {', '.join(missing)}")
    elif not ids:
        problems.append("No pose episodes found")
    elif not all(isinstance(name, str) for name in ids):
        problems.append("episode_id must be text in every row")
    if problems:
        return [], [f"{path.name}: {problem}" for problem in problems]
    starts = [row for row in range(len(ids)) if not row or ids[row] != ids[row - 1]]
    places = Counter(ids[start] for start in starts)
    problems = [
        f"{path.name}: Episode {name}: Its rows are in {count} separate places; the rows of an "
        "episode are contiguous, and an episode_id is used by one episode"
        for name, count in places.items()
        if count > 1
    ]
    episodes = []
    for start, end in zip(starts, [*starts[1:], len(ids)]):
        name = ids[start]
        if places[name] > 1:
            continue
        result = _attempt(_file_episode, table.slice(start, end - start))
        if isinstance(result, PoseFormatError):
            problems += [f"{path.name}: Episode {name}: {problem}" for problem in result.problems]
        else:
            episodes.append(result)
    return episodes, problems


def read_parquet(path: str | Path) -> list[PoseEpisode]:
    """Read every episode of one parquet file, in the order of its rows.

    The file is a table as :func:`write_parquet` writes it. Its columns are the episode fields,
    ``frame_index``, ``world_position``, ``world_rotation``, ``stop`` and any of the other row
    fields. The rows of an episode are contiguous and hold the same episode fields; an episode
    has an optional row field unless all of its rows are null there.

    Raises:
        PoseFormatError: The file or an episode in it is not valid. Every problem starts with
            the name of the file and, unless it concerns the whole file, names its episode.
        ImportError: pyarrow is not installed.
    """
    episodes, problems = _file_episodes(Path(path))
    if problems:
        raise PoseFormatError(problems)
    return episodes


def check_parquet(path: str | Path) -> tuple[int, list[str]]:
    """Validate every episode of one parquet file, see :func:`read_parquet`.

    Returns:
        The number of valid episodes, and one line for each problem. A line starts with the name
        of the file and, unless the problem concerns the whole file, names its episode.

    Raises:
        ImportError: pyarrow is not installed.
    """
    episodes, problems = _file_episodes(Path(path))
    return len(episodes), problems
