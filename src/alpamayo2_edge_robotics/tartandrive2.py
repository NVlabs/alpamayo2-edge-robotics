# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read a TartanDrive 2 recording for the offroad embodiment, and download one.

The reader applies the input contract of the ``offroad`` embodiment, which
``alpamayo2_edge_robotics.prompt`` states, to one recording: it keeps frames
``OFFROAD_FRAME_SPACING_M`` of path apart, numbers them in clips of ``OFFROAD_CLIP_FRAMES`` and
takes the goal ``OFFROAD_GOAL_FRAMES_AHEAD`` kept frames ahead. Where a drive is cut into runs
is the reader's own, simpler rule: see ``TartanDrive2Recording.runs``.

The dataset's page, https://theairlab.org/TartanDrive2/, states: "The TartanDrive 2 dataset is
licensed under a Creative Commons Attribution 4.0 International License". Nothing of the dataset
is part of this repository.
"""

import contextlib
import errno
import fcntl
import io
import os
import tarfile
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from PIL import Image

from alpamayo2_edge_robotics.future_poses import relative_poses
from alpamayo2_edge_robotics.pose_history import MAX_ODOMETRY_GAP_S
from alpamayo2_edge_robotics.prompt import (
    OFFROAD_CLIP_FRAMES,
    OFFROAD_FRAME_SPACING_M,
    OFFROAD_GOAL_FRAMES_AHEAD,
    history_frame_indices,
)

HOST = (
    "https://airlab-cloud.andrew.cmu.edu:8080/swift/v1/"
    "AUTH_ac8533a83cff4d48bc8c608ad222d330/tartandrive2/"
)
"""The dataset's public host. A recording is under ``kitti/all_topics/<recording>/``."""
RECORDING_FILES = ("gps_odom/odometry.npy", "gps_odom/timestamps.txt", "image_left_color.tar")
"""What the reader needs of a recording: GPS odometry, its times, and the left colour frames."""
EXAMPLE_RECORDING = "turnpike_warehouse_2023-09-13-19-03-05"
"""A recording with five minutes of driving: the example input of the notebooks."""

_CHUNK_BYTES = 1 << 20
_REPORT_BYTES = 1 << 28
# What the system reports for a folder without write permission, on a read-only file system,
# without space or over quota.
_CANNOT_WRITE = (errno.EACCES, errno.EPERM, errno.EROFS, errno.ENOSPC, errno.EDQUOT)


@dataclass(frozen=True)
class Observation:
    """The inputs of a prediction at one kept frame of a run, as ``offroad`` expects them.

    Attributes:
        frame_numbers: Numbers in the archive of the frames of the prompt, oldest first and
            ending with the current one.
        frame_indices: Index of each of those frames inside its clip, as the prompt states it.
        image_time_s: Unix time of the current frame, on the clock of the odometry.
        goal_m: The goal position [forward_m, left_m] in the body frame at the current frame.
    """

    frame_numbers: list[int]
    frame_indices: list[int]
    image_time_s: float
    goal_m: tuple[float, float]


def _read_odometry(folder: Path) -> np.ndarray:
    """Return rows of [time_s, x_m, y_m, qx, qy, qz, qw] with increasing times."""
    poses = np.load(folder / "odometry.npy")
    times = np.loadtxt(folder / "timestamps.txt", dtype=np.float64, ndmin=1)
    if poses.ndim != 2 or poses.shape[1] != 13 or len(poses) != len(times):
        raise ValueError(
            f"{folder} needs odometry.npy with 13 values per row (position, xyzw quaternion, "
            "velocities) and timestamps.txt with one time per row"
        )
    rows = np.column_stack([times, poses[:, :2], poses[:, 3:7]])
    # Recordings repeat some rows with the time of the row before.
    return rows[times > np.maximum.accumulate(np.concatenate([[-np.inf], times[:-1]]))]


def _index_archive(path: Path) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Return where each frame's PNG bytes are in the archive, by frame number, and its time."""
    frames = {}
    times = None
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            name = Path(member.name)
            if member.isfile() and name.suffix == ".png" and name.stem.isdigit():
                frames[int(name.stem)] = (member.offset_data, member.size)
            elif member.isfile() and name.name == "timestamps.txt":
                times = member
        if times is not None:
            times = np.loadtxt(archive.extractfile(times), dtype=np.float64, ndmin=1)
    if times is None or sorted(frames) != list(range(len(times))):
        raise ValueError(
            f"{path} needs frames 000000.png, 000001.png, ... and timestamps.txt with one time "
            "per frame"
        )
    return [frames[number] for number in range(len(times))], times


def _spaced_frames(frame_times_s: np.ndarray, odometry: np.ndarray) -> list[np.ndarray]:
    """Return, for each gap-free odometry run, the frames OFFROAD_FRAME_SPACING_M apart."""
    times = odometry[:, 0]
    runs = []
    breaks = np.flatnonzero(np.diff(times) > MAX_ODOMETRY_GAP_S) + 1
    for rows in np.split(np.arange(len(times)), breaks):
        covered = (frame_times_s >= times[rows[0]]) & (frame_times_s <= times[rows[-1]])
        numbers = np.flatnonzero(covered)
        if not len(numbers):
            continue
        positions = np.column_stack(
            [
                np.interp(frame_times_s[numbers], times[rows], odometry[rows, axis])
                for axis in (1, 2)
            ]
        )
        steps_m = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        kept = [int(numbers[0])]
        path_m = 0.0
        for number, step_m in zip(numbers[1:].tolist(), steps_m.tolist()):
            path_m += step_m
            if path_m >= OFFROAD_FRAME_SPACING_M:
                kept.append(number)
                path_m = 0.0
        runs.append(np.array(kept))
    return runs


class TartanDrive2Recording:
    """Left colour frames and GPS odometry of one recording folder.

    The folder holds ``RECORDING_FILES`` as the dataset's host serves them;
    ``download_recording`` returns such a folder.

    Attributes:
        frame_times_s: (F,) Unix time of every frame of the archive, by frame number.
        world_odometry: (N, 7) FP64 rows of [time_s, x_m, y_m, qx, qy, qz, qw] with increasing
            Unix times, as ``WaypointPolicy.predict`` takes them. The world's x axis points
            north, its y axis west; the quaternion turns the body frame (x forward, y left,
            z up) into the world.
        runs: For each stretch of odometry without a gap of more than a second, the numbers
            of the frames kept by the spacing rule of the contract: the first frame the
            stretch covers, then each frame by which the vehicle has driven
            ``OFFROAD_FRAME_SPACING_M`` since the frame kept before it. The stretches are
            this reader's own rule: it starts a run only at such a gap, not at the other
            interruptions the contract names, a repeated camera timestamp and a jump of the
            odometry position. After one of those the indices of ``observation`` are not the
            ones the contract asks for, and a goal or a pose can lie across a jump.
    """

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        self.world_odometry = _read_odometry(self.folder / "gps_odom")
        self._archive = self.folder / "image_left_color.tar"
        self._frames, self.frame_times_s = _index_archive(self._archive)
        self.runs = _spaced_frames(self.frame_times_s, self.world_odometry)

    def frame(self, number: int) -> np.ndarray:
        """Return frame ``number`` of the archive as a uint8 RGB array of shape (H, W, 3)."""
        if not 0 <= number < len(self._frames):
            raise IndexError(f"The recording has frames 0 to {len(self._frames) - 1}")
        offset, size = self._frames[number]
        with open(self._archive, "rb") as archive:
            archive.seek(offset)
            data = archive.read(size)
        return np.array(Image.open(io.BytesIO(data)).convert("RGB"))

    def observation(self, index: int, run: int = 0) -> Observation:
        """Return the inputs of a prediction at one kept frame of a run.

        Inside a run they follow the contract of the ``offroad`` embodiment. The kept frames
        are numbered in clips of ``OFFROAD_CLIP_FRAMES``, so the prompt shows frames of the
        current clip only, under their indices inside it. The goal is the position of the
        kept frame ``OFFROAD_GOAL_FRAMES_AHEAD`` later, or of the last kept frame of the run
        when fewer remain. Where a run starts is the reader's own rule: see ``runs``.

        Args:
            index: Which of the run's kept frames is the current one: an index into
                ``runs[run]``.
            run: Index into ``runs``.
        """
        frames = self.runs[run]
        if not 0 <= index < len(frames):
            raise IndexError(f"Run {run} has kept frames 0 to {len(frames) - 1}")
        clip_start = index - index % OFFROAD_CLIP_FRAMES
        indices = history_frame_indices(int(index - clip_start))
        image_time_s = float(self.frame_times_s[frames[index]])
        goal_frame = frames[min(index + OFFROAD_GOAL_FRAMES_AHEAD, len(frames) - 1)]
        goal = relative_poses(image_time_s, self.world_odometry, [self.frame_times_s[goal_frame]])
        return Observation(
            frame_numbers=[int(frames[clip_start + offset]) for offset in indices],
            frame_indices=indices,
            image_time_s=image_time_s,
            goal_m=(float(goal[0, 0]), float(goal[0, 1])),
        )


def default_cache_dir() -> Path:
    """Return the folder recordings are downloaded to.

    It is ``$EDGE_ROBOTICS_DATA/tartandrive2`` when that variable is set and
    ``~/.cache/alpamayo2-edge-robotics/tartandrive2`` otherwise.
    """
    root = os.environ.get("EDGE_ROBOTICS_DATA")
    root = Path(root) if root else Path.home() / ".cache" / "alpamayo2-edge-robotics"
    return root / "tartandrive2"


def _megabytes(size: int) -> str:
    return f"{size / 1e6:,.1f} MB"


def _open_locked(part: Path) -> BinaryIO:
    """Open a part file to append to it, unless another download is writing it."""
    file = open(part, "ab")
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        file.close()
        raise OSError(
            f"Another download is writing {part}; call again when it has finished"
        ) from None
    except OSError:
        pass  # A file system without locks: the size check before the rename has to do.
    return file


def _request(url: str, start: int, open_url: Callable[..., Any]) -> Any:
    """Ask the host for ``url`` from byte ``start`` on."""
    headers = {"Range": f"bytes={start}-"} if start else {}
    return open_url(urllib.request.Request(url, headers=headers), timeout=60)


def _fetch(url: str, target: Path, open_url: Callable[..., Any]) -> None:
    """Download ``url`` to ``target`` through a ``.part`` file that a later call continues."""
    part = target.with_name(target.name + ".part")
    with contextlib.ExitStack() as stack:
        # Without a part file nothing is created before the host has answered, so a name the
        # host does not have leaves no folder behind.
        file = stack.enter_context(_open_locked(part)) if part.exists() else None
        on_disk = os.fstat(file.fileno()).st_size if file else 0
        have = on_disk
        try:
            response = _request(url, have, open_url)
        except urllib.error.HTTPError as error:
            if error.code != 416 or not have:
                raise
            # The host has nothing after the part file, which is then complete or not
            # usable. The size of the whole file tells which.
            have = 0
            response = _request(url, 0, open_url)
        stack.enter_context(response)
        if have and response.status != 206:
            have = 0  # The host ignored the range and sends the file from its start.
        length = response.headers.get("Content-Length")
        if length is None:
            raise OSError(f"{url} does not state its size")
        total = have + int(length)
        if file is None:
            target.parent.mkdir(parents=True, exist_ok=True)
            file = stack.enter_context(_open_locked(part))
        if on_disk == total:
            print(f"Already downloaded: {part} ({_megabytes(total)})")
        else:
            file.truncate(have)
            resumed = f", continuing after {_megabytes(have)}" if have else ""
            print(f"Downloading {url} ({_megabytes(total)}) to {target}{resumed}")
            done = have
            while chunk := response.read(_CHUNK_BYTES):
                file.write(chunk)
                done += len(chunk)
                if done // _REPORT_BYTES > (done - len(chunk)) // _REPORT_BYTES:
                    print(f"  {_megabytes(done)} of {_megabytes(total)}")
            file.flush()
            on_disk = os.fstat(file.fileno()).st_size
            if on_disk != done:
                part.unlink(missing_ok=True)
                raise OSError(
                    f"{part} holds {on_disk} bytes where this download wrote {done}: something "
                    "else wrote to it. It was deleted; call again"
                )
            if done != total:
                raise OSError(f"{url} ended after {done} of {total} bytes; call again to continue")
        os.replace(part, target)


def download_recording(
    recording: str = EXAMPLE_RECORDING,
    cache_dir: str | Path | None = None,
    open_url: Callable[..., Any] = urllib.request.urlopen,
) -> Path:
    """Fetch a recording from the dataset's public host unless the cache already has it.

    Each file is written under a ``.part`` name and renamed once it is complete, so an
    interrupted call leaves nothing half-written under a final name and the next call
    continues where it stopped. While one call writes a file, a second call for the same
    file fails instead of writing to it as well. The call prints each file it downloads and
    its size. The default recording takes 2.6 GB.

    Args:
        recording: Name of the recording on the host.
        cache_dir: Folder with one folder per recording; ``default_cache_dir()`` if None.
        open_url: Called as ``open_url(request, timeout=seconds)`` to open a
            ``urllib.request.Request``; replace it to test without the network.

    Returns:
        The recording folder, for ``TartanDrive2Recording``. When the host does not send a
        file, the ``OSError`` names its address and this folder. When the folder cannot be
        written or has no room, it names the folder and ``EDGE_ROBOTICS_DATA``.
    """
    folder = Path(default_cache_dir() if cache_dir is None else cache_dir) / recording
    for name in RECORDING_FILES:
        target = folder / name
        if target.exists():
            print(f"In the cache: {target} ({_megabytes(target.stat().st_size)})")
            continue
        url = f"{HOST}kitti/all_topics/{recording}/{name}"
        try:
            _fetch(url, target, open_url)
        except urllib.error.URLError as error:
            raise OSError(
                f"The host did not send {url}: {error}. Check the name of the recording and "
                f"the connection, or put {', '.join(RECORDING_FILES)} into {folder} by hand"
            ) from error
        except OSError as error:
            if error.errno not in _CANNOT_WRITE:
                raise
            raise OSError(
                error.errno,
                f"Cannot write the cache folder {folder}: {os.strerror(error.errno)}. A "
                "recording takes gigabytes, the default one 2.6 GB. Set EDGE_ROBOTICS_DATA to "
                "a folder with room for it before you start Jupyter or Python, or pass "
                "cache_dir",
            ) from error
    return folder
