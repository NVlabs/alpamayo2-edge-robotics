# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The official SONIC gait planner and the 30 Hz reference a kinematic G1 follows.

The planner is the public ``planner_sonic.onnx`` weight. Given four reference poses and a
locomotion command it returns up to 64 poses at 30 Hz, each ``[x, y, z, qw, qx, qy, qz]`` of the
pelvis followed by the 29 joint angles in the order of the G1 MuJoCo model. The first four
returned poses approximately restate the four it was given. A new plan replaces the running
future without blending, and the planner is equivariant under planar rigid motion, so poses
and directions stay in world coordinates.

The constants and the calling convention follow ``localmotion_kplanner.hpp``,
``localmotion_kplanner_onnx.hpp`` and ``policy_parameters.hpp`` of the SONIC source at the
commit that the README's Setup pins for ``third_party/sonic``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FRAME_RATE_HZ = 30.0
QPOS_DIM = 36
CONTEXT_FRAMES = 4

IDLE = 0
SLOW_WALK = 1
"""``LocomotionMode`` values; slow walk covers 0.1 to 0.8 m/s."""

DEFAULT_HEIGHT_M = 0.788740
"""Pelvis height of the standing pose (``PlannerConfig::default_height``)."""

DEFAULT_ANGLES: tuple[float, ...] = (
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,  # left leg
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,  # right leg
    0.0, 0.0, 0.0,  # waist
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,  # left arm
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,  # right arm
)  # fmt: skip
"""The standing joint angles the planner's idle mode holds (``default_angles``)."""

RANDOM_SEED = 1234
"""``PlannerConfig::initial_random_seed``; a fixed seed keeps the gait reproducible."""

ALLOWED_PRED_NUM_TOKENS = (1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0)
"""The plan lengths the official runtime allows: 24 to 44 poses."""

REPLAN_FRAMES = 15
"""Poses followed before the reference is planned again (0.5 s). Planning much more often
makes the gait walk faster than the commanded speed."""

REPLAN_ANGLE_RAD = math.radians(5.0)
"""A command whose directions moved further than this replaces the running plan at once."""


@dataclass(frozen=True)
class Command:
    """What the body should do next: ``heading`` is the travel direction and ``facing`` the
    direction to look in, both angles in the world plane (radians).
    """

    mode: int
    speed: float
    heading: float
    facing: float

    def differs(self, other: Command) -> bool:
        """Whether ``other`` asks for something a plan made for this command does not give."""
        return (
            self.mode != other.mode
            or self.speed != other.speed
            or abs(_wrap(self.heading - other.heading)) > REPLAN_ANGLE_RAD
            or abs(_wrap(self.facing - other.facing)) > REPLAN_ANGLE_RAD
        )


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_of(qpos: np.ndarray) -> float:
    """Heading of a pose: the yaw of its pelvis quaternion."""
    w, x, y, z = (float(v) for v in qpos[3:7])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def standing_pose(x: float, y: float, yaw: float) -> np.ndarray:
    """The standing pose at a planar position, facing ``yaw``."""
    quaternion = (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
    return np.array([x, y, DEFAULT_HEIGHT_M, *quaternion, *DEFAULT_ANGLES], dtype=np.float32)


class SonicPlanner:
    """One CPU session of the planner weight.

    Args:
        weight: Path of ``planner_sonic.onnx``.
        threads: Intra-op threads of the session.
    """

    def __init__(self, weight: str | Path, threads: int = 4) -> None:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = onnxruntime.InferenceSession(
            str(weight), options, providers=["CPUExecutionProvider"]
        )

    def plan(self, context: np.ndarray, command: Command) -> np.ndarray:
        """The poses that continue ``context`` under ``command``.

        Args:
            context: ``(4, 36)`` poses to continue. The kinematic gait passes the next four
                poses of its running plan, 1/30 s apart; physics passes the last four
                recorded states, 20 / 40 / 40 ms apart.
            command: The locomotion command.

        Returns:
            ``(T, 36)`` float32 poses: the first four approximately restate ``context`` and the
            remaining poses continue it at 30 Hz.

        Raises:
            ValueError: The planner returned no pose or a non-finite one.
        """
        feed = {
            "context_mujoco_qpos": np.asarray(context, dtype=np.float32)[None],
            "mode": np.array([command.mode], dtype=np.int64),
            "target_vel": np.array([command.speed], dtype=np.float32),
            "movement_direction": _direction(command.heading),
            "facing_direction": _direction(command.facing),
            "height": np.array([-1.0], dtype=np.float32),
            "random_seed": np.array([RANDOM_SEED], dtype=np.int64),
            "has_specific_target": np.zeros((1, 1), dtype=np.int64),
            "specific_target_positions": np.zeros((1, 4, 3), dtype=np.float32),
            "specific_target_headings": np.zeros((1, 4), dtype=np.float32),
            "allowed_pred_num_tokens": np.array([ALLOWED_PRED_NUM_TOKENS], dtype=np.int64),
        }
        qpos, count = self._session.run(["mujoco_qpos", "num_pred_frames"], feed)
        frames = qpos[0, : int(count.item())]
        if len(frames) <= CONTEXT_FRAMES or not np.isfinite(frames).all():
            raise ValueError(f"the planner returned {len(frames)} usable poses")
        return frames


def _direction(angle: float) -> np.ndarray:
    return np.array([[math.cos(angle), math.sin(angle), 0.0]], dtype=np.float32)


class Gait:
    """The reference the body follows, one pose per 1/30 s.

    The reference always holds the pose being followed and at least four poses after it. A new
    plan is requested from those four poses, the way the official runtime samples its context
    from the motion it is playing, and replaces everything after the followed pose.

    Args:
        planner: Anything with ``plan(context, command)``.
        x: Start position along the world x axis, metres.
        y: Start position along the world y axis, metres.
        yaw: Start heading, radians.
    """

    fallen = False
    """A body that is its own reference cannot fall."""

    def __init__(self, planner: SonicPlanner, x: float, y: float, yaw: float) -> None:
        self._planner = planner
        self._plan = np.tile(standing_pose(x, y, yaw), (1 + CONTEXT_FRAMES, 1))
        self._command: Command | None = None
        self._age = 0
        self.planner_calls = 0
        self.frames = 0

    @property
    def pose(self) -> np.ndarray:
        """The pose being followed."""
        return self._plan[0]

    @property
    def plan(self) -> np.ndarray:
        """The pose being followed and the poses planned after it, 1/30 s apart."""
        return self._plan

    def step(self, command: Command) -> np.ndarray:
        """Advance 1/30 s under ``command`` and return the new pose."""
        if (
            self._command is None
            or self._command.differs(command)
            or self._age >= REPLAN_FRAMES
            or len(self._plan) <= 1 + CONTEXT_FRAMES
        ):
            plan = self._planner.plan(self._plan[1 : 1 + CONTEXT_FRAMES], command)
            self._plan = np.concatenate([self._plan[:1], plan])
            self._command = command
            self._age = 0
            self.planner_calls += 1
        self._plan = self._plan[1:]
        self._age += 1
        self.frames += 1
        return self._plan[0]

    def resume(self, reference: FixedGait) -> None:
        """Park at the fixed reference's current cursor and copy its counters.

        This also permits a caller to step the live gait again; the physics executor
        instead supplies a new fixed reference for its next prediction.
        """
        self._plan = np.repeat(reference.pose[None], 1 + CONTEXT_FRAMES, axis=0)
        self._command, self._age = None, 0
        self.planner_calls, self.frames = reference.planner_calls, reference.frames

    def shift(self, dx: float, dy: float) -> None:
        """Move the followed pose and everything planned after it, after the scene stopped the
        body short of where the reference went.
        """
        self._plan[:, 0] += dx
        self._plan[:, 1] += dy


class FixedGait:
    """A fixed reference with the same pose and lookahead interface as a live gait."""

    def __init__(self, poses: list[np.ndarray], commands: list[Command], calls: int) -> None:
        qpos = np.asarray(poses, dtype=np.float32)
        self._plan = np.concatenate((qpos, np.repeat(qpos[-1:], 2, axis=0)))
        self.commands = commands
        self.cursor = 0
        self.planner_calls, self.frames = calls, 0

    @property
    def pose(self) -> np.ndarray:
        """The reference pose being followed."""
        return self._plan[0]

    @property
    def plan(self) -> np.ndarray:
        """The remaining reference, padded for the tracker's lookahead."""
        return self._plan

    def step(self, command: Command) -> np.ndarray:
        """Advance one frame, holding the last pose after the reference ends."""
        if self.cursor < len(self.commands):
            self.cursor += 1
            self._plan = self._plan[1:]
        self.frames += 1
        return self.pose
