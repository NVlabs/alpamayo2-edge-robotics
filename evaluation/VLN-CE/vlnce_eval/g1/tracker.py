# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SONIC whole-body tracker: the joint targets that make a G1 follow a reference motion.

The tracker is the public ``model_encoder.onnx`` and ``model_decoder.onnx`` pair. Every 1/50 s
the encoder turns the next 0.9 s of the reference into a token, and the decoder turns that token
and the last ten ticks of what the robot measured into 29 joint position targets, which a PD
loop in the simulator follows.

The observation layout, the joint order, the gains and the action scale follow
``observation_config.yaml`` of the weights and ``g1_deploy_onnx_ref.cpp``,
``policy_parameters.hpp`` of the SONIC source at the commit that the README's Setup pins for
``third_party/sonic``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from vlnce_eval.g1.planner import DEFAULT_ANGLES

CONTROL_RATE_HZ = 50.0
JOINTS = 29

HISTORY_TICKS = 10
"""Ticks of measured state the decoder sees, oldest first."""
REFERENCE_FRAMES = 10
REFERENCE_STEP_S = 0.1
"""The encoder sees the reference now and nine more frames 0.1 s apart."""

MUJOCO_OF_ISAACLAB = (
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
    16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
)  # fmt: skip
"""The MuJoCo joint index of each joint in the order the networks use (``mujoco_to_isaaclab``)."""
ISAACLAB_OF_MUJOCO = tuple(int(i) for i in np.argsort(MUJOCO_OF_ISAACLAB))

# Motor models of the G1: reflected inertia and torque limit of each motor type, and the PD
# gains of a 10 Hz, twice critically damped loop on that inertia.
_ARMATURE = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}
_EFFORT = {"5020": 25.0, "7520_14": 88.0, "7520_22": 139.0, "4010": 5.0}
_NATURAL_FREQ = 10.0 * 2.0 * 3.1415926535
_DAMPING_RATIO = 2.0
_LEG = ("7520_22", "7520_22", "7520_14", "7520_22", "5020", "5020")
_ARM = ("5020", "5020", "5020", "5020", "5020", "4010", "4010")
_MOTOR = (*_LEG, *_LEG, "7520_14", "5020", "5020", *_ARM, *_ARM)
_DOUBLE_GAIN = (4, 5, 10, 11, 13, 14)
"""Ankles and waist roll and pitch are driven by two motors each."""


def _gains() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stiffness = np.array([_ARMATURE[m] * _NATURAL_FREQ**2 for m in _MOTOR])
    damping = np.array([2.0 * _DAMPING_RATIO * _ARMATURE[m] * _NATURAL_FREQ for m in _MOTOR])
    scale = 0.25 * np.array([_EFFORT[m] for m in _MOTOR]) / stiffness
    stiffness[list(_DOUBLE_GAIN)] *= 2.0
    damping[list(_DOUBLE_GAIN)] *= 2.0
    return stiffness, damping, scale


KP, KD, ACTION_SCALE = _gains()
"""PD gains and the radians one unit of action moves a joint, in MuJoCo joint order."""

DECODER_LAYOUT = (
    ("token_state", 64),
    ("his_base_angular_velocity_10frame_step1", 30),
    ("his_body_joint_positions_10frame_step1", 290),
    ("his_body_joint_velocities_10frame_step1", 290),
    ("his_last_actions_10frame_step1", 290),
    ("his_gravity_dir_10frame_step1", 30),
)
ENCODER_LAYOUT = (
    ("encoder_mode_4", 4),
    ("motion_joint_positions_10frame_step5", 290),
    ("motion_joint_velocities_10frame_step5", 290),
    ("motion_root_z_position_10frame_step5", 10),
    ("motion_root_z_position", 1),
    ("motion_anchor_orientation", 6),
    ("motion_anchor_orientation_10frame_step5", 60),
    ("motion_joint_positions_lowerbody_10frame_step5", 120),
    ("motion_joint_velocities_lowerbody_10frame_step5", 120),
    ("vr_3point_local_target", 9),
    ("vr_3point_local_orn_target", 12),
    ("smpl_joints_10frame_step1", 720),
    ("smpl_anchor_orientation_10frame_step1", 60),
    ("motion_joint_positions_wrists_10frame_step1", 60),
)
"""The inputs of the two networks, in order, with their sizes. The robot-motion mode of the
encoder (mode 0) fills the mode, the joint positions and velocities and the ten-frame anchor
orientation, and leaves the rest zero."""


def _offset(layout: tuple, name: str) -> int:
    return sum(size for term, size in layout[: [term for term, _ in layout].index(name)])


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def quat_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def gravity_in_body(base_quat: np.ndarray) -> np.ndarray:
    """The direction of gravity in the frame of a body with world orientation ``base_quat``."""
    return quat_matrix(base_quat).T @ np.array([0.0, 0.0, -1.0])


class SonicTracker:
    """One CPU session each of the tracker's encoder and decoder.

    Args:
        encoder: Path of ``model_encoder.onnx``.
        decoder: Path of ``model_decoder.onnx``.
        threads: Intra-op threads of each session.

    Raises:
        ValueError: A weight does not take the observation this module assembles.
    """

    def __init__(self, encoder: str | Path, decoder: str | Path, threads: int = 2) -> None:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        providers = ["CPUExecutionProvider"]
        self._encoder = onnxruntime.InferenceSession(str(encoder), options, providers=providers)
        self._decoder = onnxruntime.InferenceSession(str(decoder), options, providers=providers)
        for session, layout in ((self._encoder, ENCODER_LAYOUT), (self._decoder, DECODER_LAYOUT)):
            size = session.get_inputs()[0].shape[-1]
            if size != sum(dim for _, dim in layout):
                raise ValueError(f"the tracker weight takes {size} values, not this layout")
        self._default = np.array(DEFAULT_ANGLES, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        """Forget the measured history; the first ticks see zeros where it has none."""
        self._angular_velocity = np.zeros((HISTORY_TICKS, 3))
        self._positions = np.zeros((HISTORY_TICKS, JOINTS))
        self._velocities = np.zeros((HISTORY_TICKS, JOINTS))
        self._actions = np.zeros((HISTORY_TICKS, JOINTS))
        self._gravity = np.tile([0.0, 0.0, -1.0], (HISTORY_TICKS, 1))
        self._last_action = np.zeros(JOINTS)

    def targets(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        reference: np.ndarray,
        reference_velocity: np.ndarray,
    ) -> np.ndarray:
        """Joint position targets for the next 1/50 s.

        Args:
            qpos: Measured ``(36,)`` pose: pelvis position, quaternion (w first) and the joint
                angles in MuJoCo order.
            qvel: Measured ``(35,)`` velocity: pelvis linear velocity, pelvis angular velocity in
                the pelvis frame, and the joint velocities.
            reference: ``(10, 36)`` reference poses, now and every 0.1 s after, in the world
                frame of ``qpos``.
            reference_velocity: ``(10, 29)`` joint velocities of those poses, MuJoCo order.

        Returns:
            ``(29,)`` joint angles in MuJoCo order.
        """
        isaaclab = list(MUJOCO_OF_ISAACLAB)
        base_quat = np.asarray(qpos[3:7], dtype=np.float64)
        self._push(self._angular_velocity, qvel[3:6])
        self._push(
            self._positions, (np.asarray(qpos[7:], dtype=np.float64) - self._default)[isaaclab]
        )
        self._push(self._velocities, np.asarray(qvel[6:], dtype=np.float64)[isaaclab])
        self._push(self._actions, self._last_action)
        self._push(self._gravity, gravity_in_body(base_quat))

        encoder_input = np.zeros(sum(size for _, size in ENCODER_LAYOUT), dtype=np.float32)
        start = _offset(ENCODER_LAYOUT, "motion_joint_positions_10frame_step5")
        encoder_input[start : start + 290] = reference[:, 7:][:, isaaclab].reshape(-1)
        start = _offset(ENCODER_LAYOUT, "motion_joint_velocities_10frame_step5")
        encoder_input[start : start + 290] = reference_velocity[:, isaaclab].reshape(-1)
        start = _offset(ENCODER_LAYOUT, "motion_anchor_orientation_10frame_step5")
        to_base = quat_conjugate(base_quat)
        for index, pose in enumerate(reference):
            # The reference pelvis seen from the robot's: the first two columns of the rotation.
            rotation = quat_matrix(quat_multiply(to_base, np.asarray(pose[3:7], dtype=np.float64)))
            encoder_input[start + 6 * index : start + 6 * index + 6] = rotation[:, :2].reshape(-1)
        token = self._encoder.run(None, {"obs_dict": encoder_input[None]})[0][0]

        decoder_input = np.concatenate(
            [
                token,
                self._angular_velocity.reshape(-1),
                self._positions.reshape(-1),
                self._velocities.reshape(-1),
                self._actions.reshape(-1),
                self._gravity.reshape(-1),
            ]
        ).astype(np.float32)
        action = self._decoder.run(None, {"obs_dict": decoder_input[None]})[0][0].astype(np.float64)
        self._last_action = action
        return self._default + action[list(ISAACLAB_OF_MUJOCO)] * ACTION_SCALE

    @staticmethod
    def _push(history: np.ndarray, value: np.ndarray) -> None:
        history[:-1] = history[1:]
        history[-1] = value


def torques(
    target: np.ndarray, qpos: np.ndarray, qvel: np.ndarray, limit: np.ndarray
) -> np.ndarray:
    """The PD torque towards ``target`` at the measured joint state, within the motor limits."""
    return np.clip(KP * (target - qpos[7:]) - KD * qvel[6:], -limit, limit)


def tilt_rad(base_quat: np.ndarray) -> float:
    """How far a body with orientation ``base_quat`` leans from upright."""
    return math.acos(float(np.clip(-gravity_in_body(base_quat)[2], -1.0, 1.0)))
