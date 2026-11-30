# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cameras: the pinhole that is rendered, where it is mounted and its pose in the world.

A camera is an ideal pinhole with the principal point at the image centre. It looks along its
own -z, with +y up and +x to the right. It is mounted either above the ground point of the body
(the benchmark camera) or on a link of a robot (the G1 head camera). Poses are in the world
frame of :mod:`a2e_robotics_rendering.conventions`.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import ArrayLike

from a2e_robotics_rendering.conventions import (
    TOLERANCE,
    multiply_quaternions,
    normalize_quaternion,
    rotate,
)

_CAMERA_FOLDER = Path(__file__).resolve().parent / "cameras"


@dataclass(frozen=True)
class BodyMount:
    """A camera above the ground point of the body that turns with the body.

    ``height_m`` is measured up from the ground. ``pitch_down_deg`` tilts the view below the
    horizon; 0 is level.
    """

    height_m: float
    pitch_down_deg: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.height_m) or not -90.0 <= self.pitch_down_deg <= 90.0:
            raise ValueError("A body mount has a finite height and a pitch within 90 degrees")


@dataclass(frozen=True)
class LinkMount:
    """A camera fixed to a link of a robot.

    ``position`` is the camera centre in the link frame, in metres. ``rotation`` is the unit
    quaternion ``[x, y, z, w]`` that takes a vector from the camera frame to the link frame.
    Both may be given as any sequence of numbers and are kept as tuples.
    """

    link: str
    position: tuple[float, float, float]
    rotation: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        position = np.asarray(self.position, dtype=np.float64)
        rotation = np.asarray(self.rotation, dtype=np.float64)
        if not isinstance(self.link, str) or not self.link:
            raise ValueError("A link mount names its link")
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("A link mount position is three finite numbers, in metres")
        if rotation.shape != (4,) or not abs(np.linalg.norm(rotation) - 1.0) <= TOLERANCE:
            raise ValueError("A link mount rotation is a unit quaternion [x, y, z, w]")
        # Tuples keep a mount comparable and hashable when it was given arrays or lists.
        object.__setattr__(self, "position", tuple(position.tolist()))
        object.__setattr__(self, "rotation", tuple(rotation.tolist()))


def _pixels(side: Any) -> int:
    """A side of a raster as an ``int``; numpy's whole numbers count, true and false do not."""
    try:
        pixels = None if isinstance(side, (bool, np.bool_)) else int(operator.index(side))
    except TypeError:
        pixels = None
    if pixels is None or pixels < 1:
        raise ValueError("A camera raster is a whole number of pixels, at least one")
    return pixels


@dataclass(frozen=True)
class Camera:
    """An ideal pinhole camera and its mount.

    ``width`` and ``height`` are the raster in pixels and ``hfov_deg`` is the horizontal field
    of view in degrees.
    """

    name: str
    width: int
    height: int
    hfov_deg: float
    mount: BodyMount | LinkMount

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("A camera has a name")
        for side in ("width", "height"):
            object.__setattr__(self, side, _pixels(getattr(self, side)))
        if not 0.0 < self.hfov_deg < 180.0:
            raise ValueError("A field of view lies between 0 and 180 degrees")
        if not isinstance(self.mount, (BodyMount, LinkMount)):
            raise ValueError("A camera is mounted on the body or on a link")


def _fields(data: Any, names: tuple[str, ...], what: str) -> dict[str, Any]:
    if not isinstance(data, dict) or set(data) != set(names):
        raise ValueError(f"{what} has exactly the fields {', '.join(names)}")
    return data


def _camera(data: Any) -> Camera:
    data = _fields(data, ("name", "width", "height", "hfov_deg", "mount"), "A camera")
    mount = data["mount"]
    kind = mount.get("type") if isinstance(mount, dict) else None
    if kind == "body":
        _fields(mount, ("type", "height_m", "pitch_down_deg"), "A body mount")
        mount = BodyMount(float(mount["height_m"]), float(mount["pitch_down_deg"]))
    elif kind == "link":
        _fields(mount, ("type", "link", "position", "rotation"), "A link mount")
        mount = LinkMount(
            mount["link"],
            tuple(float(value) for value in mount["position"]),
            tuple(float(value) for value in mount["rotation"]),
        )
    else:
        raise ValueError("mount.type is body or link")
    return Camera(data["name"], data["width"], data["height"], float(data["hfov_deg"]), mount)


def shipped_cameras() -> tuple[str, ...]:
    """Names of the cameras shipped with the library, which :func:`load_camera` takes."""
    return tuple(path.stem for path in sorted(_CAMERA_FOLDER.glob("*.yaml")))


def load_camera(path_or_name: str | Path) -> Camera:
    """Read a camera file, or one of the cameras shipped with the library by its name.

    Shipped: ``benchmark``, the camera of the evaluation's benchmark mode, and ``g1_d455``, the
    head camera of its G1 mode.

    Raises:
        FileNotFoundError: Neither a shipped camera nor a file.
        ValueError: The file does not describe a camera.
    """
    shipped = {path.stem: path for path in sorted(_CAMERA_FOLDER.glob("*.yaml"))}
    path = shipped.get(str(path_or_name), Path(path_or_name))
    if not path.is_file():
        raise FileNotFoundError(
            f"{path_or_name} is neither a camera file nor a shipped camera ({', '.join(shipped)})"
        )
    try:
        return _camera(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (TypeError, ValueError, yaml.YAMLError) as error:
        raise ValueError(f"{path}: {error}") from error


def camera_pose_from_body(
    camera: Camera, world_position: ArrayLike, world_rotation: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """World pose of a camera mounted on the body.

    Args:
        camera: A camera with a :class:`BodyMount`.
        world_position: Ground point of the body, shape (3,) or (N, 3).
        world_rotation: Level rotation of the body, shape (4,) or (N, 4).

    Returns:
        The camera position and rotation, with the shapes of the arguments.

    Raises:
        ValueError: The camera is mounted on a link.
    """
    mount = camera.mount
    if not isinstance(mount, BodyMount):
        raise ValueError(f"Camera {camera.name} is mounted on a link, not on the body")
    position = np.asarray(world_position, dtype=np.float64) + [0.0, mount.height_m, 0.0]
    # Looking down is a negative turn about the camera's +x.
    half = -math.radians(mount.pitch_down_deg) / 2.0
    pitch = [math.sin(half), 0.0, 0.0, math.cos(half)]
    return position, normalize_quaternion(multiply_quaternions(world_rotation, pitch))


def camera_pose_from_link(
    camera: Camera, link_position: ArrayLike, link_rotation: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """World pose of a camera mounted on a robot link.

    Args:
        camera: A camera with a :class:`LinkMount`.
        link_position: World position of the link's origin, shape (3,) or (N, 3).
        link_rotation: Rotation from the link frame to the world, shape (4,) or (N, 4).

    Returns:
        The camera position and rotation, with the shapes of the arguments.

    Raises:
        ValueError: The camera is mounted on the body.
    """
    mount = camera.mount
    if not isinstance(mount, LinkMount):
        raise ValueError(f"Camera {camera.name} is mounted on the body, not on a link")
    position = np.asarray(link_position, dtype=np.float64) + rotate(link_rotation, mount.position)
    return position, normalize_quaternion(multiply_quaternions(link_rotation, mount.rotation))
