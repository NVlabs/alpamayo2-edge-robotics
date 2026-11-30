# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read from measured odometry where a vehicle went after an image, as a prediction states it."""

import math

import numpy as np
from numpy.typing import ArrayLike

from alpamayo2_edge_robotics.pose_history import _Odometry, _wrap


def relative_poses(
    image_time_s: float, world_odometry: ArrayLike, times_s: ArrayLike
) -> np.ndarray:
    """Express the world poses at given times in the body frame at image time.

    Args:
        image_time_s: Time of the current image on the odometry clock.
        world_odometry: Rows of [time_s, x_m, y_m] followed by a world yaw in radians or a
            body-to-world xyzw quaternion, as ``build_pose_history`` takes them.
        times_s: (N,) times on the same clock, before or after the image. Each must lie in
            the gap-free odometry run that covers the image; nothing is extrapolated.

    Returns:
        (N, 3) FP64 [forward_m, left_m, yaw_rad]: x forward, y left, yaw positive to the
        left, interpolated like the pose history.
    """
    odometry = _Odometry(np.asarray(world_odometry, dtype=np.float64))
    run = odometry.run(image_time_s)
    if run is None:
        raise ValueError(odometry.not_covered(image_time_s))
    times = np.asarray(times_s, dtype=np.float64)
    if times.ndim != 1 or not np.isfinite(times).all():
        raise ValueError("Give a one-dimensional array of finite times")
    x, y, yaw = odometry.pose(image_time_s)
    cos, sin = math.cos(yaw), math.sin(yaw)
    poses = np.empty((len(times), 3))
    for row, time_s in enumerate(times.tolist()):
        if odometry.run(time_s) != run:
            raise ValueError(
                f"The odometry run of the image, {run[0]:.3f} s to {run[1]:.3f} s, does not "
                f"cover {time_s:.3f} s, {time_s - image_time_s:+.3f} s from the image"
            )
        other_x, other_y, other_yaw = odometry.pose(time_s)
        dx, dy = other_x - x, other_y - y
        poses[row] = (cos * dx + sin * dy, -sin * dx + cos * dy, _wrap(other_yaw - yaw))
    return poses


def future_poses(
    image_time_s: float, world_odometry: ArrayLike, horizon: int, interval_s: float
) -> np.ndarray:
    """Return the poses a vehicle reached after an image, in the form of a prediction.

    Args:
        image_time_s: Time of the current image on the odometry clock.
        world_odometry: Rows as ``build_pose_history`` takes them. They must reach
            ``horizon * interval_s`` past the image without a gap.
        horizon: Number of poses: the checkpoint's ``action_horizon``.
        interval_s: Seconds between poses: the embodiment's ``action_interval_s``.

    Returns:
        (horizon, 3) FP32 [forward_m, left_m, yaw_rad] in the body frame at image time, at
        ``interval_s``, ``2 * interval_s``, ... after the image: what
        ``WaypointPolicy.predict`` returns for an embodiment whose waypoints are spaced in
        time.
    """
    if type(horizon) is not int or horizon <= 0 or not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("The pose horizon and interval must be positive")
    offsets = np.arange(1, horizon + 1) * interval_s
    poses = relative_poses(image_time_s, world_odometry, image_time_s + offsets)
    poses = poses.astype(np.float32)
    if not np.isfinite(poses).all():
        raise ValueError("Relative odometry exceeds the FP32 range")
    return poses
