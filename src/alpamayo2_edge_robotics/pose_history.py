# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sample measured odometry into the past poses an embodiment with a clock conditions on."""

import math

import numpy as np
from numpy.typing import ArrayLike

MAX_ODOMETRY_GAP_S = 1.0
"""Odometry samples further apart than this are not interpolated across."""


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _slerp(first: np.ndarray, second: np.ndarray, fraction: float) -> np.ndarray:
    """Interpolate xyzw quaternions along the shorter arc."""
    first, second = np.array([first, second]) / np.linalg.norm([first, second], axis=1)[:, None]
    dot = float(np.dot(first, second))
    if dot < 0:
        second, dot = -second, -dot
    dot = min(1.0, dot)
    if dot > 0.9995:
        result = first * (1 - fraction) + second * fraction
    else:
        angle = math.acos(dot)
        result = (
            math.sin((1 - fraction) * angle) * first + math.sin(fraction * angle) * second
        ) / math.sin(angle)
    return result / np.linalg.norm(result)


class _Odometry:
    """World poses over time, interpolated to planar (x, y, yaw)."""

    def __init__(self, rows: np.ndarray) -> None:
        if rows.ndim != 2 or rows.shape[1] not in (4, 7) or not len(rows):
            raise ValueError(
                "Odometry rows are [time_s, x_m, y_m] followed by yaw_rad or an xyzw quaternion"
            )
        if not np.isfinite(rows).all():
            raise ValueError("Odometry must be finite")
        self.times = rows[:, 0]
        self.positions = rows[:, 1:3]
        if (np.diff(self.times) <= 0).any():
            raise ValueError("Odometry times must increase")
        self.quaternions = None
        self.yaws = None
        if rows.shape[1] == 4:
            self.yaws = rows[:, 3]
        else:
            norms = np.linalg.norm(rows[:, 3:], axis=1, keepdims=True)
            if (norms == 0).any():
                raise ValueError("Odometry quaternions must be nonzero")
            self.quaternions = rows[:, 3:] / norms

    def run(self, time_s: float) -> tuple[float, float] | None:
        """Return the first and last time of the gap-free run that covers ``time_s``, if any."""
        if not math.isfinite(time_s):
            raise ValueError("The image time must be finite")
        if not self.times[0] <= time_s <= self.times[-1]:
            return None
        breaks = np.flatnonzero(np.diff(self.times) > MAX_ODOMETRY_GAP_S) + 1
        run = int(np.searchsorted(self.times[breaks], time_s, side="right"))
        end = breaks[run] - 1 if run < len(breaks) else len(self.times) - 1
        if time_s > self.times[end]:
            return None
        return float(self.times[breaks[run - 1] if run else 0]), float(self.times[end])

    def not_covered(self, image_time_s: float) -> str:
        """Say, with the times involved, why no run covers an image time."""
        first, last = float(self.times[0]), float(self.times[-1])
        if image_time_s < first:
            reason = f"the first row is at {first:.3f} s, {first - image_time_s:.3f} s after it"
        elif image_time_s > last:
            reason = f"the last row is at {last:.3f} s, {image_time_s - last:.3f} s before it"
        else:
            after = int(np.searchsorted(self.times, image_time_s))
            reason = (
                f"it lies between the rows at {self.times[after - 1]:.3f} s and "
                f"{self.times[after]:.3f} s, which are more than {MAX_ODOMETRY_GAP_S:g} s apart"
            )
        return (
            f"The image time {image_time_s:.3f} s is not inside a gap-free run of the "
            f"odometry: {reason}"
        )

    def pose(self, time_s: float) -> tuple[float, float, float]:
        """Interpolate the pose at a time inside a run."""
        right = int(np.searchsorted(self.times, time_s))
        orientations = self.yaws if self.quaternions is None else self.quaternions
        xy = self.positions[right]
        orientation = orientations[right]
        if self.times[right] != time_s:
            left = right - 1
            fraction = (time_s - self.times[left]) / (self.times[right] - self.times[left])
            xy = self.positions[left] + fraction * (xy - self.positions[left])
            if self.quaternions is None:
                orientation = orientations[left] + fraction * _wrap(
                    orientation - orientations[left]
                )
            else:
                orientation = _slerp(orientations[left], orientation, fraction)
        if self.quaternions is not None:
            # The full orientation is interpolated before its forward axis is projected to
            # the ground plane.
            qx, qy, qz, qw = orientation
            orientation = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return float(xy[0]), float(xy[1]), float(orientation)


def build_pose_history(
    image_time_s: float, world_odometry: ArrayLike, horizon: int, interval_s: float
) -> dict[str, np.ndarray]:
    """Express past world poses in the body frame at image time.

    Args:
        image_time_s: Time of the current image on the odometry clock.
        world_odometry: Rows of [time_s, x_m, y_m] followed by a world yaw in radians or a
            body-to-world xyzw quaternion. Use quaternions for 3D odometry. The image time
            must lie between two rows that are at most a second apart, or on a row: nothing
            is extrapolated, so the newest row cannot be older than the image.
        horizon: Number of poses, ``interval_s`` apart and ending at image time.
        interval_s: Seconds between poses.

    Returns:
        ``pose_history`` (horizon, 3) FP32 [forward_m, left_m, yaw_rad], oldest first;
        ``pose_history_mask`` (horizon, 3); ``pose_history_time_s`` (horizon,) FP32 seconds
        relative to the image; ``pose_history_time_mask`` (horizon,). Poses from before the
        odometry run that covers the image are zero and masked.
    """
    if type(horizon) is not int or horizon <= 0 or not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("The pose horizon and interval must be positive")
    odometry = _Odometry(np.asarray(world_odometry, dtype=np.float64))
    run = odometry.run(image_time_s)
    if run is None:
        raise ValueError(odometry.not_covered(image_time_s))
    start = run[0]
    offsets = np.arange(1 - horizon, 1) * interval_s
    measured = image_time_s + offsets >= start
    x, y, yaw = odometry.pose(image_time_s)
    cos, sin = math.cos(yaw), math.sin(yaw)
    poses = np.zeros((horizon, 3), dtype=np.float32)
    for slot in np.flatnonzero(measured):
        past_x, past_y, past_yaw = odometry.pose(image_time_s + offsets[slot])
        dx, dy = past_x - x, past_y - y
        poses[slot] = (cos * dx + sin * dy, -sin * dx + cos * dy, _wrap(past_yaw - yaw))
    if not np.isfinite(poses).all():
        raise ValueError("Relative odometry exceeds the FP32 range")
    return {
        "pose_history": poses,
        "pose_history_mask": np.repeat(measured[:, None], 3, axis=1),
        "pose_history_time_s": np.where(measured, offsets, 0.0).astype(np.float32),
        "pose_history_time_mask": measured,
    }
