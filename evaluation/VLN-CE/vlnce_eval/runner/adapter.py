# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Turn a predicted waypoint chunk into motion of the official discrete agent.

An executor carries out one prediction. ``start`` prepares the body for an episode and may
return its first observation, ``moves`` says what a prediction asks for (nothing means STOP)
and ``execute`` performs it, yielding one ``(label, observation)`` per step the episode
records. ``body_record`` is what a step row holds of the body beyond the poses the simulator
states. ``fallen`` says the body is down, which ends the episode as a failure.
:class:`BenchmarkExecutor` is the official VLN-CE body: discrete forward and turn actions.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

STOP = "stop"
MOVE_FORWARD = "move_forward"
TURN_LEFT = "turn_left"
TURN_RIGHT = "turn_right"

POSE_DIM = 3
"""Columns of a chunk row: x (m), y (m), yaw (rad)."""

MAX_ACTIONS = 4
SEGMENT_X_M = 0.05
SEGMENT_YAW_RAD = 0.05


def validate_chunk(chunk: np.ndarray) -> np.ndarray:
    """Return ``chunk`` as finite float64 cumulative ``(N, 3)`` poses.

    Raises:
        ValueError: Wrong shape, or a NaN / Inf entry.
    """
    poses = np.asarray(chunk, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != POSE_DIM or poses.shape[0] < 1:
        raise ValueError(f"chunk must have shape (R, {POSE_DIM}) with R >= 1, got {poses.shape}")
    if not np.all(np.isfinite(poses)):
        raise ValueError("chunk contains NaN or Inf")
    return poses


def moving_segments(chunk: np.ndarray) -> list[tuple[int, str]]:
    """The first four non-stationary segments of a chunk as ``(waypoint index, action)``.

    A segment is the difference between successive waypoints, the first one from the origin.
    Compare absolute x and unwrapped yaw differences, ignore y and skip stationary segments.
    """
    previous = np.zeros(3, dtype=np.float32)
    segments = []
    for index, pose in enumerate(validate_chunk(chunk)):
        segment = pose - previous
        previous = pose
        x, yaw = float(segment[0]), float(segment[2])
        if abs(x) < SEGMENT_X_M and abs(yaw) < SEGMENT_YAW_RAD:
            continue
        if abs(x) / 0.25 >= abs(yaw) * 12.0 / np.pi:
            segments.append((index, MOVE_FORWARD))
        else:
            segments.append((index, TURN_LEFT if yaw > 0 else TURN_RIGHT))
    return segments[:MAX_ACTIONS]


def trajectory_to_actions(chunk: np.ndarray) -> list[str]:
    """Convert finite cumulative ``(N, 3)`` poses to at most four discrete actions.

    An empty result means immediate STOP.
    """
    return [action for _, action in moving_segments(chunk)]


class BenchmarkExecutor:
    """The official discrete agent: each move is one forward or turn action."""

    name = "benchmark"
    fallen = False

    def start(self, env: Any) -> None:
        """Nothing to prepare: the simulator holds this body, and the reset observation is its
        first view.
        """

    def moves(self, chunk: np.ndarray) -> list[str]:
        return trajectory_to_actions(chunk)

    def report(self) -> dict[str, Any]:
        """Nothing beyond the actions themselves."""
        return {}

    def body_record(self) -> dict[str, Any]:
        """Nothing: the simulator's agent is the whole body."""
        return {}

    def execute(
        self, env: Any, moves: list[str], steps_left: int
    ) -> Iterator[tuple[str, Mapping[str, Any]]]:
        for action in moves[:steps_left]:
            if env.episode_over:
                return
            yield action, env.step(action)
