# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A G1 that walks under physics.

The body is a MuJoCo model of the robot on flat ground. The gait planner supplies the reference
motion, as it does for the kinematic body, and the SONIC tracker turns that reference and the
measured state into joint targets 50 times a second. The pose the evaluation uses is the
simulated one, so tracking error, loss of balance and falls are part of what is evaluated.

The ground is flat and holds nothing else: the scene decides where the body may go, as it does
for the kinematic body, and a wall moves the simulated world under the robot instead of pushing
on it. The joint dynamics and the 5 ms physics step are those of the simulation that ships
with the SONIC source (``gear_sonic/utils/mujoco_sim``).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from vlnce_eval.g1.planner import (
    CONTEXT_FRAMES,
    FRAME_RATE_HZ,
    Command,
    FixedGait,
    Gait,
    SonicPlanner,
)
from vlnce_eval.g1.tracker import (
    CONTROL_RATE_HZ,
    REFERENCE_FRAMES,
    REFERENCE_STEP_S,
    SonicTracker,
    tilt_rad,
    torques,
)

PHYSICS_STEP_S = 0.005
PHYSICS_STEPS_PER_TICK = 4

JOINT_DAMPING = 0.05
JOINT_ARMATURE = 0.01
JOINT_FRICTION = 0.2
WRIST_FRICTION = 0.1
"""Passive joint dynamics of the official simulation model."""

SETTLE_S = 1.0
"""Standing time before an episode, which fills the tracker's history."""

FALL_HEIGHT_M = 0.45
FALL_TILT_RAD = math.radians(60.0)
"""The body is down when its pelvis is lower or leans further than this."""


REFERENCE_FOOT_HEIGHT_M = 0.02
"""Maximum support-sphere height for the reference to end with both feet down."""


def load_model(model_xml: str | Path, scene_boxes: Any = None) -> Any:
    """The robot on flat ground, optionally with static scene boxes.

    The meshes only draw the robot: contacts use the model's spheres and cylinders and the mass
    comes from its inertial elements, so a checkout that left the mesh files out simulates the
    same robot. With scene boxes, keep the nonvisual mesh hulls as additional contacts
    against the scene only; the original primitives still support the robot on the floor.
    """
    import mujoco

    root = ET.parse(model_xml).getroot()
    if scene_boxes is not None:
        compiler = root.find("compiler")
        compiler.set("meshdir", str(Path(model_xml).parent / compiler.get("meshdir", "")))
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag == "mesh" or (child.tag == "geom" and "mesh" in child.attrib):
                if scene_boxes is None or (
                    child.tag == "geom"
                    and child.get("contype") == "0"
                    and child.get("conaffinity") == "0"
                ):
                    parent.remove(child)
                elif child.tag == "geom":
                    # Mesh hulls contact the scene, not the floor or the robot itself.
                    child.attrib.update(contype="4", conaffinity="0", density="0", margin="0")
    if scene_boxes is not None:
        world = root.find("worldbody")
        for index, box in enumerate(scene_boxes):
            ET.SubElement(
                world,
                "geom",
                name=f"stage_obstacle_{index:06d}",
                type="box",
                pos=" ".join(format(float(x), ".17g") for x in box[:3]),
                size=" ".join(format(float(x), ".17g") for x in box[3:]),
                contype="2",
                conaffinity="5",
                friction="1 .005 .0001",
                margin="0",
            )
    for joint in root.iter("joint"):
        if joint.get("type") == "free" or joint.get("name") is None:
            continue
        joint.set("damping", str(JOINT_DAMPING))
        joint.set("armature", str(JOINT_ARMATURE))
        wrist = "wrist_pitch" in joint.get("name") or "wrist_yaw" in joint.get("name")
        joint.set("frictionloss", str(WRIST_FRICTION if wrist else JOINT_FRICTION))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.timestep = PHYSICS_STEP_S
    return model


def _slerp(a: np.ndarray, b: np.ndarray, weight: float) -> np.ndarray:
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b, dot = -b, -dot
    if dot > 0.9995:
        mixed = a + weight * (b - a)
    else:
        angle = math.acos(dot)
        mixed = (math.sin((1.0 - weight) * angle) * a + math.sin(weight * angle) * b) / math.sin(
            angle
        )
    return mixed / np.linalg.norm(mixed)


class SimulatedBody:
    """A G1 in MuJoCo that tracks the planner's reference.

    It answers what :class:`~vlnce_eval.g1.planner.Gait` answers, with the simulated pose in
    place of the reference.

    Args:
        planner: The gait planner.
        tracker: The whole-body tracker.
        model: The compiled robot model (:func:`load_model`).
        x: Start position along the world x axis, metres.
        y: Start position along the world y axis, metres.
        yaw: Start heading, radians.
    """

    def __init__(
        self,
        planner: SonicPlanner,
        tracker: SonicTracker,
        model: Any,
        x: float,
        y: float,
        yaw: float,
    ) -> None:
        import mujoco

        self._mujoco = mujoco
        self._model = model
        self._data = mujoco.MjData(model)
        self._tracker = tracker
        self.planner = planner
        self._live_gait = Gait(planner, x, y, yaw)
        self._gait: Gait | FixedGait = self._live_gait
        self._limit = model.jnt_actfrcrange[1:, 1].copy()
        # Reference poses of the last two frames: a control tick starts up to 1/30 + 1/50 s
        # behind the frame the reference is at.
        self._past = [self._gait.pose.copy(), self._gait.pose.copy()]
        self._behind_s = 0.0
        self._offset = np.zeros(2)
        self.tracking_error_m = 0.0
        self._support_geoms = None
        self._reference_data = mujoco.MjData(model)
        tracker.reset()
        self._data.qpos[:] = self._gait.pose
        mujoco.mj_forward(model, self._data)
        # Stand on the ground: the lowest contact sphere of the feet touches it.
        lowest = min(
            self._data.geom_xpos[g, 2] - model.geom_size[g, 0]
            for g in range(model.ngeom)
            if model.geom_bodyid[g] != 0 and model.geom_contype[g]
        )
        self._data.qpos[2] -= lowest
        mujoco.mj_forward(model, self._data)
        for _ in range(int(SETTLE_S * CONTROL_RATE_HZ)):
            self._tick(0.0)
        pose = self.pose  # The scene offset is zero until the first accepted gait frame.
        self.planning_history: deque[np.ndarray] = deque(
            (pose.copy() for _ in range(CONTEXT_FRAMES)), maxlen=CONTEXT_FRAMES
        )

    @property
    def pose(self) -> np.ndarray:
        """The simulated pose, in the frame of the scene."""
        pose = self._data.qpos.copy()
        pose[:2] += self._offset
        return pose

    @property
    def fallen(self) -> bool:
        qpos = self._data.qpos
        return bool(qpos[2] < FALL_HEIGHT_M or tilt_rad(qpos[3:7]) > FALL_TILT_RAD)

    @property
    def planner_calls(self) -> int:
        return self._gait.planner_calls

    def _foot_groups(self) -> list[set[int]]:
        """The two foot/ankle groups used by contact and reference support checks."""
        if self._support_geoms is None:
            self._support_geoms = [set(), set()]
            for geom in range(self._model.ngeom):
                body = int(self._model.geom_bodyid[geom])
                while body:
                    name = self._model.body(body).name or ""
                    if "ankle" in name or "foot" in name:
                        self._support_geoms[0 if "left" in name else 1].add(geom)
                        break
                    body = int(self._model.body_parentid[body])
        return self._support_geoms

    @property
    def double_support(self) -> bool:
        """Whether both foot/ankle groups have a contact within 2 mm."""
        groups = self._foot_groups()
        touching = [False, False]
        for contact in self._data.contact:
            if contact.dist <= 0.002 and abs(float(contact.frame[2])) >= 0.5:
                a, b = int(contact.geom1), int(contact.geom2)
                for side, group in enumerate(groups):
                    if (a in group and self._model.geom_bodyid[b] == 0) or (
                        b in group and self._model.geom_bodyid[a] == 0
                    ):
                        touching[side] = True
        return all(touching)

    def record_pose(self) -> None:
        """Retain the accepted pose in planner coordinates after scene root correction.

        Gait frames span 1, 2, 2 control ticks in turn, so these actual states are
        20 / 40 / 40 ms apart, rather than uniformly spaced at the planner's 30 Hz.
        """
        pose = self.pose
        pose[:2] -= self._offset
        self.planning_history.append(pose)

    def planning_position(self, x: float, y: float) -> tuple[float, float]:
        """Convert a scene position to the planner's translated coordinate frame."""
        return x - self._offset[0], y - self._offset[1]

    @contextmanager
    def follow_reference(self, reference: FixedGait) -> Iterator[None]:
        """Follow a fixed reference, then park the live gait at its current cursor.

        Restore its counters too. The physics executor supplies another fixed reference
        next time; it does not step the live gait after settling.
        """
        original = self._live_gait
        reference.planner_calls += original.planner_calls
        reference.frames = original.frames
        # step() replaces the first history slot before the tracker reads it.
        self._past[1] = self.planning_history[-2].copy()
        self._gait = reference
        try:
            yield
        finally:
            original.resume(reference)
            self._gait = original

    def reference_feet_down(self, pose: np.ndarray) -> bool:
        """Whether each reference foot has a sphere within the support height."""
        mj, model = self._mujoco, self._model
        data = self._reference_data
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        return all(
            min(
                data.geom_xpos[g, 2] - model.geom_size[g, 0]
                for g in group
                if model.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE and model.geom_contype[g]
            )
            <= REFERENCE_FOOT_HEIGHT_M
            for group in self._foot_groups()
        )

    def step(self, command: Command) -> np.ndarray:
        """Advance 1/30 s under ``command`` and return the new pose."""
        self._past = [self._past[1], self._gait.pose.copy()]
        self._gait.step(command)
        self._behind_s += 1.0 / FRAME_RATE_HZ
        tick_s = 1.0 / CONTROL_RATE_HZ
        while self._behind_s >= tick_s - 1e-9:
            self._tick(-self._behind_s)
            self._behind_s -= tick_s
        reference = self._gait.pose
        self.tracking_error_m = float(np.hypot(*(self._data.qpos[:2] - reference[:2])))
        return self.pose

    def shift(self, dx: float, dy: float) -> None:
        """Move the body in the scene after the scene stopped it short: the simulated ground
        slides under the robot.
        """
        self._offset += (dx, dy)

    def _tick(self, at_s: float) -> None:
        """One control tick: targets from the reference ``at_s`` seconds from the frame the
        reference is at, then four physics steps under PD control.
        """
        times = at_s + REFERENCE_STEP_S * np.arange(REFERENCE_FRAMES)
        reference = np.stack([self._reference(t) for t in times])
        later = np.stack([self._reference(t + 1.0 / CONTROL_RATE_HZ)[7:] for t in times])
        velocity = (later - reference[:, 7:]) * CONTROL_RATE_HZ
        data = self._data
        target = self._tracker.targets(data.qpos, data.qvel, reference, velocity)
        for _ in range(PHYSICS_STEPS_PER_TICK):
            data.ctrl[:] = torques(target, data.qpos, data.qvel, self._limit)
            self._physics_step()

    def _physics_step(self) -> None:
        """Advance one native physics step."""
        self._mujoco.mj_step(self._model, self._data)

    def _reference(self, at_s: float) -> np.ndarray:
        """The reference pose ``at_s`` seconds from the frame the reference is at; past the end
        of the plan it holds the last pose.
        """
        plan = self._gait.plan
        position = at_s * FRAME_RATE_HZ + len(self._past)
        last = len(self._past) + len(plan) - 1
        position = min(max(position, 0.0), float(last))
        low = min(int(position), last - 1)
        weight = position - low
        first, second = (
            self._past[i] if i < len(self._past) else plan[i - len(self._past)]
            for i in (low, low + 1)
        )
        pose = (1.0 - weight) * first + weight * second
        pose[3:7] = _slerp(
            np.asarray(first[3:7], dtype=np.float64),
            np.asarray(second[3:7], dtype=np.float64),
            weight,
        )
        return pose
