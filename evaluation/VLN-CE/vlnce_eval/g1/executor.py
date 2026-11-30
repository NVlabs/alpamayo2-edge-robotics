# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Carry out a prediction by walking a G1 through it.

The body walks to where the prediction's first four moving segments end, facing the way it
travels, so turns along the way are made while walking. It turns on the spot only to face a
destination far off its heading, and at the destination when the prediction ends with a turn.
The SONIC planner supplies the whole-body reference. A kinematic body takes that reference as
its pose. A simulated body is given one reference per prediction, planned from where it is,
and tracks it to its end under physics; the next prediction follows when both feet are down.
The simulated body is not steered to where the reference ends and is usually handed over short
of it.
It may fall, which ends the episode. The scene accepts each 1/30 s of root motion or stops it
at an obstacle, and the camera the robot carries is rendered from the accepted body pose.

The episode records a step whenever the body has moved 0.25 m or turned 15 degrees since the
last one, the sizes of the discrete actions the policy's history was sampled at, and once more
when the prediction is done, so the next prediction starts from where the body is.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import numpy as np

from vlnce_eval.g1.kinematics import MountedCamera
from vlnce_eval.g1.planner import (
    CONTEXT_FRAMES,
    FRAME_RATE_HZ,
    IDLE,
    REPLAN_FRAMES,
    SLOW_WALK,
    Command,
    FixedGait,
    yaw_of,
)
from vlnce_eval.runner.adapter import (
    MOVE_FORWARD,
    TURN_LEFT,
    TURN_RIGHT,
    moving_segments,
    validate_chunk,
)
from vlnce_eval.runner.extra_measures import GaitFrame
from vlnce_eval.runner.step_poses import link_pose

WALK_SPEED_MPS = 0.4
"""Walking speed commanded to the gait planner in both G1 modes. The planned motion and the
simulated body do not move at exactly this speed."""
SUPPORT_WAIT_S = 0.5
"""Maximum extra time for a supporting reference pose or a double-support handoff."""
STEP_M = 0.25
STEP_RAD = math.pi / 12.0
"""Motion between two recorded steps: one discrete forward or turn action."""

POSITION_TOLERANCE_M = 0.08
"""A waypoint counts as reached inside this distance; the pelvis sways about 0.05 m."""
YAW_TOLERANCE_RAD = math.radians(3.0)
TURN_GAIN = 2.0
TURN_LEAD_RAD = math.radians(15.0)
"""A turn on the spot aims past its target by ``TURN_GAIN`` times what is left, up to
``TURN_LEAD_RAD``: told to face a direction, the body settles short of it. With physics the
reference decides when the turn ends, and the simulated body is usually handed over several
degrees short of the target."""
TURN_FIRST_RAD = math.radians(30.0)
"""A waypoint further off the heading than this is faced on the spot before walking."""

PURSUIT_S = 10.0
"""Simulated time one prediction may take before the policy is asked again."""
STALL_S = 1.0
STALL_SPEED_MPS = 0.06
"""Walking that the scene stops and that gets nowhere is blocked: less than this far, on
average, over ``STALL_S``. A simulated body sways while a wall holds it, so single frames do
not tell, and it is slow to start walking, which is not being blocked."""


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class G1Executor:
    """A G1 that walks with the SONIC planner's gait.

    Args:
        body: Makes the body of an episode from its start ``(x, y, yaw)``: a
            :class:`~vlnce_eval.g1.planner.Gait` or a
            :class:`~vlnce_eval.g1.physics.SimulatedBody`.
        camera: The camera the body carries.

    Attributes:
        scene_collision: Use native scene forces instead of navmesh sliding. The body
            factory then also takes ``scene_path`` and ``floor_height`` keywords.
        on_gait_frame: When set, called after every 1/30 s of gait with its
            :class:`~vlnce_eval.runner.extra_measures.GaitFrame`.
    """

    name = "g1"

    def __init__(self, body: Callable[[float, float, float], Any], camera: MountedCamera) -> None:
        self._new_body = body
        self._camera = camera
        self._body: Any = None
        self._feet = np.zeros(3, dtype=np.float32)
        self._recorded = (0.0, 0.0, 0.0)
        # The body pose and the height of the ground the last frame was rendered at.
        self._rendered: tuple[np.ndarray, float] | None = None
        self._report: dict[str, Any] = {}
        self.on_gait_frame: Callable[[GaitFrame], None] | None = None
        self.scene_collision = False

    def start(self, env: Any) -> Mapping[str, Any]:
        """Stand the body at the episode's start pose and return what its camera sees."""
        pose = env.agent_pose()
        if self.scene_collision:
            self._feet = env.feet()
            self._body = self._new_body(
                pose.x,
                pose.y,
                pose.yaw,
                scene_path=env.current_episode.scene_id,
                floor_height=float(self._feet[1]),
            )
            qpos = self._body.pose
            self._feet = np.array([qpos[0], self._feet[1], -qpos[1]])
        else:
            self._body = self._new_body(pose.x, pose.y, pose.yaw)
            self._feet = env.feet()
        self._recorded = self._pose()
        self._report = {}
        position, rotation = self._camera.pose(self._body.pose)
        self._rendered = (np.array(self._body.pose, dtype=np.float64), float(self._feet[1]))
        heading = math.atan2(rotation[1, 0], rotation[0, 0]) if self.scene_collision else pose.yaw
        observation = env.view(self._feet, heading, position, rotation)
        if self.scene_collision:
            env.refresh_pose_metrics()
        return observation

    def moves(self, chunk: np.ndarray) -> list[list[Any]]:
        """The segments to follow, as ``[action, x, y, yaw]`` with the waypoint each ends at."""
        poses = validate_chunk(chunk)
        return [[action, *poses[index].tolist()] for index, action in moving_segments(chunk)]

    def report(self) -> dict[str, Any]:
        """Return frame/planner counts, target counts and the prediction's termination reason.

        Physics rows replace reached targets with planned-reference completion and include
        reference length, support-wait frames, body distance and signed heading error at
        handoff, and whether both feet then support the body.
        """
        return dict(self._report)

    def body_record(self) -> dict[str, Any]:
        """What a step row holds of the walking body, for the pose its frame was rendered at.

        ``body_heading`` is the yaw of the pelvis in the planar frame, radians.
        ``mount_link_position`` and ``mount_link_rotation`` are the world pose of the link that
        carries the camera: metres in the simulator's frame (y up), and the unit quaternion
        ``[x, y, z, w]`` from the link's axes (x forward, y left, z up) to that frame.
        ``body_qpos`` is the body pose, ``(36,)`` as the planner gives it.
        """
        assert self._rendered is not None, "start() comes first"
        qpos, ground_height = self._rendered
        return {
            "body_heading": yaw_of(qpos),
            **link_pose(*self._camera.link_pose(qpos), ground_height),
            "body_qpos": tuple(qpos.tolist()),
            **({"scene_collision_enabled": True} if self.scene_collision else {}),
        }

    @property
    def fallen(self) -> bool:
        """Whether the body is down, which ends the episode."""
        return self._body is not None and bool(self._body.fallen)

    def execute(
        self, env: Any, moves: list[list[Any]], steps_left: int
    ) -> Iterator[tuple[str, Mapping[str, Any]]]:
        assert self._body is not None, "start() comes first"
        anchor = env.agent_pose()
        cos, sin = math.cos(anchor.yaw), math.sin(anchor.yaw)
        # One destination: where the last segment ends. Its heading matters only when that
        # segment is a turn; after a forward segment the body already faces the way it came.
        action, x, y, yaw = moves[-1]
        start = (anchor.x, anchor.y)
        end = (anchor.x + cos * x - sin * y, anchor.y + sin * x + cos * y)
        targets: list[tuple] = [(True, start, end, 0.0)]
        if action != MOVE_FORWARD:
            targets.append((False, end, end, anchor.yaw + yaw))
        calls_before = self._body.planner_calls
        self._report = {"gait_frames": 0, "turn_frames": 0, "blocked_frames": 0}
        index = 0
        walked: deque = deque(maxlen=int(STALL_S * FRAME_RATE_HZ) + 1)
        ended = "reached"
        for _ in range(int(PURSUIT_S * FRAME_RATE_HZ)):
            x, y, yaw = self._pose()
            command = None
            while index < len(targets) and command is None:
                command = self._command(targets[index], x, y, yaw)
                if command is None:
                    index += 1
            if command is None:
                break
            self._advance(env, command)
            x, y, yaw = self._pose()
            self._report["gait_frames"] += 1
            self._report["turn_frames"] += command.mode == IDLE
            if self._body.fallen:
                ended = "fell"
                break
            if command.mode != SLOW_WALK:
                walked.clear()
            else:
                stopped = (
                    self._body.scene_contact_events
                    if self.scene_collision
                    else self._report["blocked_frames"]
                )
                walked.append((x, y, stopped))
                then_x, then_y, stopped_before = walked[0]
                if (
                    len(walked) == walked.maxlen
                    and stopped > stopped_before
                    and math.hypot(x - then_x, y - then_y) < STALL_SPEED_MPS * STALL_S
                ):
                    ended = "blocked"
                    break
            label = self._step_label(x, y, yaw, complete=True)
            if label is not None:
                yield label, self._record(env)
                steps_left -= 1
                if steps_left == 0 or env.episode_over:
                    ended = "step_cap"
                    break
        else:
            ended = "timeout"
        self._report.update(
            planner_calls=self._body.planner_calls - calls_before,
            targets=len(targets),
            reached=index,
            ended=ended,
        )
        label = self._step_label(*self._pose(), complete=False)
        if label is not None and steps_left > 0 and not env.episode_over:
            yield label, self._record(env)

    def _pose(self) -> tuple[float, float, float]:
        qpos = self._body.pose
        return float(qpos[0]), float(qpos[1]), yaw_of(qpos)

    def _command(self, target: tuple, x: float, y: float, yaw: float) -> Command | None:
        """The command that pursues ``target``, or ``None`` once it is reached or passed.

        A target is ``(walk or turn, start point, end point, heading at the end)``.
        """
        walk, (start_x, start_y), (target_x, target_y), target_yaw = target
        if not walk:
            left = _wrap(target_yaw - yaw)
            if abs(left) <= YAW_TOLERANCE_RAD:
                return None
            aim = target_yaw + max(-TURN_LEAD_RAD, min(TURN_LEAD_RAD, TURN_GAIN * left))
            return Command(IDLE, 0.0, aim, aim)
        dx, dy = target_x - x, target_y - y
        passed = dx * (target_x - start_x) + dy * (target_y - start_y) <= 0.0
        if passed or math.hypot(dx, dy) <= POSITION_TOLERANCE_M:
            return None
        bearing = math.atan2(dy, dx)
        if abs(_wrap(bearing - yaw)) > TURN_FIRST_RAD:
            return Command(IDLE, 0.0, bearing, bearing)
        return Command(SLOW_WALK, WALK_SPEED_MPS, bearing, bearing)

    def _advance(self, env: Any, command: Command) -> None:
        """Follow the reference for 1/30 s as far as the scene allows."""
        qpos = self._body.step(command)
        blocked = False
        if self.scene_collision:
            self._feet = np.array([qpos[0], self._feet[1], -qpos[1]])
        else:
            self._feet = env.try_step(self._feet, float(qpos[0]), float(qpos[1]))
            dx, dy = float(self._feet[0]) - float(qpos[0]), -float(self._feet[2]) - float(qpos[1])
            blocked = math.hypot(dx, dy) > 1e-4
            if blocked:
                self._body.shift(dx, dy)
                self._report["blocked_frames"] += 1
        if self.on_gait_frame is not None:
            # The arrays are copies: what a listener does with them cannot reach the body.
            self.on_gait_frame(
                GaitFrame(
                    body_pose=np.array(self._body.pose),
                    blocked=blocked,
                    world_position=np.array(self._feet),
                    walking=command.mode == SLOW_WALK,
                    scene_contact_recent=bool(
                        self.scene_collision and self._body.scene_contact_recent
                    ),
                )
            )

    def _step_label(self, x: float, y: float, yaw: float, complete: bool) -> str | None:
        """The action name of the motion since the last recorded step.

        With ``complete`` only a whole step counts; without, any motion left over does.
        """
        moved = math.hypot(x - self._recorded[0], y - self._recorded[1])
        turned = _wrap(yaw - self._recorded[2])
        if complete and moved < STEP_M and abs(turned) < STEP_RAD:
            return None
        if not complete and moved < 0.01 and abs(turned) < math.radians(1.0):
            return None
        if moved / STEP_M >= abs(turned) / STEP_RAD:
            return MOVE_FORWARD
        return TURN_LEFT if turned > 0 else TURN_RIGHT

    def _record(self, env: Any) -> Mapping[str, Any]:
        """Render from the accepted body pose and make it the episode's next step."""
        qpos = self._body.pose
        position, rotation = self._camera.pose(qpos)
        heading = math.atan2(rotation[1, 0], rotation[0, 0])
        self._recorded = self._pose()
        self._rendered = (np.array(qpos, dtype=np.float64), float(self._feet[1]))
        return env.place(self._feet, heading, position, rotation)


class PhysicsExecutor(G1Executor):
    """Track one fixed SONIC reference per prediction and hand off at its end.

    The reference decides arrival; pursuing the swaying body into an endpoint tolerance
    can make it hunt. Walking commands keep the shared cruise speed throughout the reference.
    """

    def __init__(self, body: Callable[[float, float, float], Any], camera: MountedCamera) -> None:
        super().__init__(body, camera)
        self._frozen: FixedGait | None = None
        self._complete = False
        self._support_wait = 0

    def _advance(self, env: Any, command: Command) -> None:
        """Retain the accepted pose and count the bounded support wait."""
        assert self._frozen is not None
        if self._frozen.cursor >= len(self._frozen.commands):
            self._support_wait += 1
        super()._advance(env, command)
        self._body.record_pose()

    def _reference_command(self, target: tuple, pose: np.ndarray) -> Command | None:
        """Evaluate the common command against the reference, rather than the body."""
        return G1Executor._command(self, target, float(pose[0]), float(pose[1]), yaw_of(pose))

    def _freeze(self, targets: list[tuple], budget: int) -> tuple[FixedGait, bool]:
        """Plan once from actual history, ending on a supporting reference pose."""
        context = deque((q.copy() for q in self._body.planning_history), maxlen=CONTEXT_FRAMES)
        poses, commands = [context[-1].copy()], []
        calls = index = 0
        tail = np.empty((0, poses[0].size), dtype=np.float32)
        while len(commands) < budget:
            command = None
            while index < len(targets) and command is None:
                command = self._reference_command(targets[index], poses[-1])
                if command is None:
                    index += 1
            if command is None:
                break
            prediction = self._body.planner.plan(np.asarray(context, dtype=np.float32), command)[
                CONTEXT_FRAMES:
            ]
            calls += 1
            keep = min(REPLAN_FRAMES, len(prediction), budget - len(commands))
            if keep == 0:
                raise ValueError("SONIC returns no new reference frames")
            for frame in range(keep):
                pose = prediction[frame].copy()
                poses.append(pose)
                commands.append(command)
                context.append(pose)
                if self._reference_command(targets[index], pose) is None:
                    index += 1
                    tail = prediction[frame + 1 :]
                    break
            else:
                tail = prediction[keep:]
        complete = index >= len(targets)
        if complete and commands and not self._body.reference_feet_down(poses[-1]):
            for pose in tail[: min(round(SUPPORT_WAIT_S * FRAME_RATE_HZ), budget - len(commands))]:
                poses.append(pose.copy())
                commands.append(commands[-1])
                if self._body.reference_feet_down(pose):
                    break
        return FixedGait(poses, commands, calls), complete

    def execute(
        self, env: Any, moves: list[list[Any]], steps_left: int
    ) -> Iterator[tuple[str, Mapping[str, Any]]]:
        """Track the reference within the common frame, step and termination loop."""
        anchor = env.agent_pose()
        cos, sin = math.cos(anchor.yaw), math.sin(anchor.yaw)
        action, x, y, yaw = moves[-1]
        start = self._body.planning_position(anchor.x, anchor.y)
        end = (start[0] + cos * x - sin * y, start[1] + sin * x + cos * y)
        targets = [(True, start, end, 0.0)]
        if action != MOVE_FORWARD:
            targets.append((False, end, end, anchor.yaw + yaw))
        self._frozen, complete = self._freeze(targets, round(PURSUIT_S * FRAME_RATE_HZ))
        calls = self._frozen.planner_calls
        self._complete, self._support_wait = complete, 0
        world_end = (anchor.x + end[0] - start[0], anchor.y + end[1] - start[1])
        if action != MOVE_FORWARD:
            target_heading = anchor.yaw + yaw
        elif x == 0.0 and y == 0.0:
            target_heading = anchor.yaw
        else:
            target_heading = math.atan2(world_end[1] - anchor.y, world_end[0] - anchor.x)
        with self._body.follow_reference(self._frozen):
            try:
                yield from super().execute(env, moves, steps_left)
            finally:
                if "ended" in self._report:
                    x, y, heading = self._pose()
                    self._report.pop("reached", None)
                    self._report.update(
                        planner_calls=calls,
                        targets=len(targets),
                        ended=(
                            "reference_end"
                            if self._report["ended"] == "reached"
                            else self._report["ended"]
                        ),
                        reference_frames=len(self._frozen.commands),
                        reference_complete=bool(complete),
                        support_wait_frames=self._support_wait,
                        turn_frames=self._report["turn_frames"] - self._support_wait,
                        body_distance_to_target_m=math.hypot(world_end[0] - x, world_end[1] - y),
                        body_heading_error_rad=_wrap(target_heading - heading),
                        handoff_double_support=bool(self._body.double_support),
                    )

    def _command(self, target: tuple, x: float, y: float, yaw: float) -> Command | None:
        """Serve reference commands, then hand off as soon as both feet support the body."""
        assert self._frozen is not None
        if self._frozen.cursor < len(self._frozen.commands):
            return self._frozen.commands[self._frozen.cursor]
        waiting = self._support_wait < round(SUPPORT_WAIT_S * FRAME_RATE_HZ)
        if not self._complete or self._body.double_support or not waiting:
            return None
        heading = yaw_of(self._frozen.pose)
        return Command(IDLE, 0.0, heading, heading)
