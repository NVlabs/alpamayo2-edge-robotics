# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pose of a camera mounted on the G1, from its calibration and the official robot model.

The camera is fixed to a link of the robot, the torso for a head camera, a few joints above
the pelvis. The chain between the two is read from the G1 MuJoCo model of the SONIC source, so
the joint order, offsets and axes are the ones the planner's poses refer to. Where the camera
sits on the link, and its raster and intrinsics, come from a camera file such as
``vlnce_eval/configs/cameras/g1_d455.yaml``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import yaml

ROOT_BODY = "pelvis"


@dataclass(frozen=True)
class Link:
    """One body on the chain: its fixed offset from the parent and the hinge that moves it."""

    position: np.ndarray
    rotation: np.ndarray
    joint: int
    axis: np.ndarray


def _vector(text: str | None, default: tuple[float, ...]) -> np.ndarray:
    return np.array(default if text is None else [float(v) for v in text.split()], dtype=np.float64)


def _quaternion_matrix(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis / np.linalg.norm(axis)
    c, s = math.cos(angle), math.sin(angle)
    return np.array(
        [
            [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
        ]
    )


def read_chain(model_xml: str | Path, link: str) -> list[Link]:
    """The links from the pelvis up to ``link`` in a G1 MuJoCo model.

    Joint indices count the hinges in document order, which is the order of the 29 joint
    angles in a planner pose.

    Raises:
        ValueError: The model has no chain of single hinges at the body origin from the pelvis
            to ``link``.
    """
    root = ElementTree.parse(model_xml).getroot()
    hinges = [j.get("name") for j in root.iter("joint") if j.get("type", "hinge") == "hinge"]

    def descend(body: ElementTree.Element, path: list[ElementTree.Element]) -> list | None:
        path = [*path, body]
        if body.get("name") == link:
            return path
        for child in body.findall("body"):
            found = descend(child, path)
            if found is not None:
                return found
        return None

    pelvis = next((b for b in root.iter("body") if b.get("name") == ROOT_BODY), None)
    path = None if pelvis is None else descend(pelvis, [])
    if path is None:
        raise ValueError(f"{model_xml} has no {ROOT_BODY} to {link} chain")
    links = []
    for body in path[1:]:
        joints = body.findall("joint")
        if len(joints) != 1 or np.any(_vector(joints[0].get("pos"), (0, 0, 0))):
            raise ValueError(f"{body.get('name')} is not moved by one hinge at its origin")
        links.append(
            Link(
                position=_vector(body.get("pos"), (0, 0, 0)),
                rotation=_quaternion_matrix(_vector(body.get("quat"), (1, 0, 0, 0))),
                joint=hinges.index(joints[0].get("name")),
                axis=_vector(joints[0].get("axis"), (0, 0, 1)),
            )
        )
    return links


@dataclass(frozen=True)
class BodyCamera:
    """A camera and where it is mounted on the robot.

    ``position`` and ``rotation`` place the OpenCV optical frame (z along the view, x to the
    right of the image, y down) in ``link``: the camera centre in metres and the optical axes as
    the columns of a rotation matrix.
    """

    width: int
    height: int
    fx: float
    link: str
    position: np.ndarray
    rotation: np.ndarray

    @property
    def hfov_deg(self) -> float:
        """Horizontal field of view of the pinhole, degrees."""
        return math.degrees(2.0 * math.atan(self.width / (2.0 * self.fx)))

    @classmethod
    def load(cls, path: str | Path) -> BodyCamera:
        """Read a camera file.

        Raises:
            ValueError: The mount rotation is not a proper rotation matrix.
        """
        data = yaml.safe_load(Path(path).read_text())
        rotation = np.array(data["mount"]["rotation"], dtype=np.float64)
        if rotation.shape != (3, 3) or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6):
            raise ValueError(f"{path}: mount.rotation is not a rotation matrix")
        if np.linalg.det(rotation) < 0:
            raise ValueError(f"{path}: mount.rotation is a reflection")
        return cls(
            width=int(data["image"]["width"]),
            height=int(data["image"]["height"]),
            fx=float(data["intrinsics"]["fx"]),
            link=str(data["mount"]["link"]),
            position=np.array(data["mount"]["position"], dtype=np.float64),
            rotation=rotation,
        )


class MountedCamera:
    """The pose of a body camera for any pose of the robot.

    Args:
        model_xml: The G1 MuJoCo model of the SONIC source.
        camera: The camera and its mount.
    """

    def __init__(self, model_xml: str | Path, camera: BodyCamera) -> None:
        self._chain = read_chain(model_xml, camera.link)
        self._mount_position = camera.position
        # From the optical axes (right, down, view) to the forward, left and up directions.
        right, down, view = camera.rotation.T
        self._mount_rotation = np.column_stack([view, -right, -down])

    def link_pose(self, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pose of the link that carries the camera for a planner pose.

        Returns:
            The position ``(3,)`` of the link's origin in the pose's world (z up, metres) and
            the rotation ``(3, 3)`` whose columns are the link's own axes in that world.
        """
        position = np.asarray(qpos[:3], dtype=np.float64)
        rotation = _quaternion_matrix(np.asarray(qpos[3:7], dtype=np.float64))
        for link in self._chain:
            position = position + rotation @ link.position
            angle = float(qpos[7 + link.joint])
            rotation = rotation @ link.rotation @ _axis_rotation(link.axis, angle)
        return position, rotation

    def pose(self, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Camera position and rotation for a planner pose.

        Returns:
            The position ``(3,)`` in the pose's world (z up, metres) and the rotation ``(3, 3)``
            whose columns are the camera's forward, left and up directions in that world.
        """
        position, rotation = self.link_pose(qpos)
        return position + rotation @ self._mount_position, rotation @ self._mount_rotation
