# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The frames a prompt shows, and the waypoint labels of a row."""

import math
import operator

import numpy as np
from numpy.typing import ArrayLike

from a2e_robotics_rendering.conventions import TOLERANCE, world_to_planar

HISTORY_FRAMES = 8
"""Frames in a prompt, the current one included."""


def history_frame_indices(current_index: int) -> list[int]:
    """Return the episode frames a prompt shows when the latest frame has this index.

    Indices count the frames of an episode in order, from 0: in a pose episode they are row
    numbers, not values of ``frame_index``.

    The latest frame comes last. Up to seven earlier ones are spread evenly between the first
    frame of the episode and the frame before the latest. This is the rule of
    ``alpamayo2_edge_robotics.prompt.history_frame_indices``, which the checkpoint was trained
    with. The history of a late frame reaches back over the whole episode, so every row of an
    episode has to be rendered.

    Raises:
        TypeError: ``current_index`` is not a whole number.
        ValueError: ``current_index`` is negative.
    """
    current_index = int(operator.index(current_index))
    if current_index < 0:
        raise ValueError("Frame indices start at zero")
    earlier = min(current_index, HISTORY_FRAMES - 1)
    if not earlier:
        return [current_index]
    spread = np.linspace(0, current_index - 1, earlier, dtype=np.int32)
    return np.unique(spread).tolist() + [current_index]


WAYPOINTS = 8
"""Waypoints in a label: the horizon the checkpoint predicts."""


def waypoints_from_poses(
    positions: ArrayLike, rotations: ArrayLike, stop: ArrayLike, row: int
) -> np.ndarray:
    """Label one row of an episode with the body poses of the rows after it.

    Waypoint ``k`` is the pose ``k + 1`` rows later as ``[forward_m, left_m, yaw_rad]`` in the
    frame of this row: x forward, y left, yaw positive to the left and in ``[-pi, pi)``. The
    path ends at the first row flagged ``stop``, or at the last row when none is, and later
    waypoints hold that pose. A row at or after the end has nowhere to go: its label is all
    zeros, which a policy reads as STOP.

    Args:
        positions: Ground points of the body in the world frame, shape (N, 3). Heights are
            not used.
        rotations: Unit quaternions ``[x, y, z, w]`` of the body, shape (N, 4). Only their
            ground headings are used.
        stop: One flag per row, shape (N,).
        row: The row to label, counted from 0.

    Returns:
        The waypoints, float64 of shape (8, 3).

    Raises:
        ValueError: The arrays do not describe the same rows or are not finite, a rotation is
            not a unit quaternion, or ``row`` is not one of the rows.
    """
    positions = np.asarray(positions, dtype=np.float64)
    rotations = np.asarray(rotations, dtype=np.float64)
    stop = np.asarray(stop, dtype=bool)
    rows = stop.size
    if stop.ndim != 1 or positions.shape != (rows, 3) or rotations.shape != (rows, 4):
        raise ValueError("Give positions (N, 3), rotations (N, 4) and stop (N,) for the same rows")
    if not np.isfinite(positions).all() or not np.isfinite(rotations).all():
        raise ValueError("Poses must be finite")
    # The heading of a rotation that is not of unit length would be wrong without any sign of it.
    if (np.abs(np.linalg.norm(rotations, axis=1) - 1.0) > TOLERANCE).any():
        raise ValueError("Rotations must be unit quaternions [x, y, z, w]")
    if not 0 <= row < rows:
        raise ValueError(f"Row {row} is not one of the {rows} rows")
    stopped = np.flatnonzero(stop)
    last = int(stopped[0]) if len(stopped) else rows - 1
    waypoints = np.zeros((WAYPOINTS, 3), dtype=np.float64)
    if row >= last:
        return waypoints
    x, y, yaw = world_to_planar(positions, rotations)
    future = np.minimum(row + 1 + np.arange(WAYPOINTS), last)
    dx, dy = x[future] - x[row], y[future] - y[row]
    cos, sin = math.cos(yaw[row]), math.sin(yaw[row])
    waypoints[:, 0] = cos * dx + sin * dy
    waypoints[:, 1] = -sin * dx + cos * dy
    waypoints[:, 2] = (yaw[future] - yaw[row] + math.pi) % (2.0 * math.pi) - math.pi
    return waypoints
