# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where the body and the camera are, as a run records it.

Every row of ``steps.jsonl`` carries the poses of one row of a pose episode, the format of the
rendering library ``a2e_robotics_rendering``, and ``protocol.json`` describes the camera of the
run with the fields of that library's camera files. A finished run can therefore be turned into
pose episodes (``vlnce_eval.runner.export_poses``) and its frames can be rendered again.

Poses are in the simulator's world frame: y up, metres. A rotation is a unit quaternion
``[x, y, z, w]`` from the frame of a body, a camera or a link to the world. A body and a camera
look along their own ``-z`` with ``+y`` up; a link keeps the axes of its robot model.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from a2e_robotics_rendering.camera import BodyMount, Camera, LinkMount
from a2e_robotics_rendering.conventions import (
    body_rotation_from_yaw,
    planar_point_to_world,
    planar_rotation_to_world,
)

POSE_FIELDS = ("world_position", "world_rotation", "camera_position", "camera_rotation")
"""The poses every step row holds: the body's ground point with its level heading, and the
camera the frame of the step was rendered from."""
LINK_FIELDS = ("mount_link_position", "mount_link_rotation")
"""The pose of the link that carries the camera, which the rows of a walking body also hold."""

BENCHMARK_CAMERA = "benchmark"
"""Name of the camera of benchmark mode, which is also its name in the rendering library. The
official agent carries it here; it is not the camera of the official protocol."""


def _values(array: Any) -> tuple[float, ...]:
    """Plain numbers that a reader of the row cannot change."""
    return tuple(np.asarray(array, dtype=np.float64).tolist())


def step_poses(env: Any, yaw: float) -> dict[str, tuple[float, ...]]:
    """The body and camera poses of the step the environment is at.

    Args:
        env: The environment: ``feet()`` is the body's ground point and ``camera_pose()`` the
            pose of the camera, as the simulator holds them.
        yaw: Planar heading of the step, radians.

    Returns:
        ``world_position`` (3 values) and ``world_rotation`` (4 values, level: the heading
        ``yaw``), ``camera_position`` and ``camera_rotation``.
    """
    camera_position, camera_rotation = env.camera_pose()
    return {
        "world_position": _values(env.feet()),
        "world_rotation": _values(body_rotation_from_yaw(yaw)),
        "camera_position": _values(camera_position),
        "camera_rotation": _values(camera_rotation),
    }


def link_pose(
    position: np.ndarray, axes: np.ndarray, ground_height: float
) -> dict[str, tuple[float, ...]]:
    """The world pose of a robot link from its pose over flat ground.

    Args:
        position: Origin of the link in the planar frame, ``(3,)``: z is its height above the
            ground the robot stands on, metres.
        axes: ``(3, 3)`` with the link's own axes as columns, in the planar frame.
        ground_height: World y of that ground, metres.

    Returns:
        ``mount_link_position`` (3 values) and ``mount_link_rotation`` (4 values).
    """
    raised = np.asarray(position, dtype=np.float64) + [0.0, 0.0, ground_height]
    return {
        "mount_link_position": _values(planar_point_to_world(raised)),
        "mount_link_rotation": _values(planar_rotation_to_world(axes)),
    }


def _camera_record(camera: Camera) -> dict[str, Any]:
    """A camera with the fields of a camera file of the rendering library."""
    mount = camera.mount
    if isinstance(mount, BodyMount):
        placed: dict[str, Any] = {
            "type": "body",
            "height_m": mount.height_m,
            "pitch_down_deg": mount.pitch_down_deg,
        }
    else:
        placed = {
            "type": "link",
            "link": mount.link,
            "position": list(mount.position),
            "rotation": list(mount.rotation),
        }
    return {
        "name": camera.name,
        "width": camera.width,
        "height": camera.height,
        "hfov_deg": camera.hfov_deg,
        "mount": placed,
    }


def benchmark_camera(sensor: Mapping[str, Any]) -> dict[str, Any]:
    """The camera of benchmark mode, as ``protocol.json`` records it.

    Args:
        sensor: The simulator's camera settings (``camera`` of the habitat protocol summary):
            ``width``, ``height``, ``hfov`` in degrees, and the sensor's ``position`` and
            ``orientation`` on the agent.

    Returns:
        ``name``, ``width``, ``height``, ``hfov_deg`` and ``mount``: the height of the camera
        above the body's ground point and its pitch.

    Raises:
        ValueError: The sensor is not level above the ground point, which this record and the
            camera named ``benchmark`` cannot describe.
    """
    position: Sequence[float] = sensor["position"]
    if position[0] or position[2] or any(sensor["orientation"]):
        raise ValueError(f"the camera is not level above the body's ground point: {dict(sensor)}")
    mount = BodyMount(height_m=float(position[1]), pitch_down_deg=0.0)
    return _camera_record(
        Camera(BENCHMARK_CAMERA, sensor["width"], sensor["height"], float(sensor["hfov"]), mount)
    )


def link_camera(name: str, sensor: Mapping[str, Any], body_camera: Any) -> dict[str, Any]:
    """A camera that a robot carries on one of its links, as ``protocol.json`` records it.

    Args:
        name: Name of the camera.
        sensor: The simulator's camera settings: ``width``, ``height`` and ``hfov`` in degrees
            are what is rendered.
        body_camera: The camera file of the body
            (:class:`vlnce_eval.g1.kinematics.BodyCamera`): its ``link``, and ``position`` and
            ``rotation`` of the OpenCV optical frame in that link.

    Returns:
        ``name``, ``width``, ``height``, ``hfov_deg`` and ``mount``: the link, the camera
        centre in the link (metres) and the rotation ``[x, y, z, w]`` from the camera frame
        (x right, y up, looking along ``-z``) to the link.
    """
    right, down, view = np.asarray(body_camera.rotation, dtype=np.float64).T
    rotation = _quaternion(np.column_stack([right, -down, -view]).tolist())
    mount = LinkMount(body_camera.link, tuple(body_camera.position), rotation)
    return _camera_record(
        Camera(name, sensor["width"], sensor["height"], float(sensor["hfov"]), mount)
    )


def _quaternion(matrix: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """The unit quaternion ``[x, y, z, w]``, with ``w >= 0``, of a rotation matrix.

    Sums, products and square roots only, so that every machine records the same digits: a
    resumed run compares ``protocol.json`` with what it would write, value by value.
    """
    (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = matrix
    # Four times the square of each component, less one: the largest one divides best.
    squares = (xx - yy - zz, yy - xx - zz, zz - xx - yy, xx + yy + zz)
    largest = squares.index(max(squares))
    root = math.sqrt(1.0 + squares[largest]) / 2.0
    scale = 0.25 / root
    if largest == 0:
        x, y, z, w = root, (xy + yx) * scale, (xz + zx) * scale, (zy - yz) * scale
    elif largest == 1:
        x, y, z, w = (xy + yx) * scale, root, (yz + zy) * scale, (xz - zx) * scale
    elif largest == 2:
        x, y, z, w = (xz + zx) * scale, (yz + zy) * scale, root, (yx - xy) * scale
    else:
        x, y, z, w = (zy - yz) * scale, (xz - zx) * scale, (yx - xy) * scale, root
    length = math.sqrt(x * x + y * y + z * z + w * w)
    if w < 0.0:
        length = -length
    return x / length, y / length, z / length, w / length
