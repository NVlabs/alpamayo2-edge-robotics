# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frames and rotations, and the conversions between the world and the evaluation's planar poses.

World frame: Habitat's, y up, metres. A rotation is a unit quaternion stored as ``[x, y, z, w]``
that takes a vector from the frame of a body, a camera or a link to the world frame. A body and
a camera look along their own -z, with +y up and +x to the right, so a level body rotation is a
rotation about +y.

Planar frame: the ground plane of the evaluation with z up: ``x = x_world``, ``y = -z_world``,
``z = y_world``. A planar pose is ``(x, y, yaw)``, with ``yaw`` the heading of the view
direction in radians, counter-clockwise seen from above: ``pi / 2`` at the identity rotation.

Every function takes one item or a stack of them: the shapes in the docstrings may have leading
dimensions, which broadcast.
"""

import numpy as np
from numpy.typing import ArrayLike

PLANAR_TO_WORLD = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
"""Takes a vector of the planar frame to the world frame."""

TOLERANCE = 1e-6
"""How far the length of a rotation may be from 1, and the x and z of a level one from 0."""

_VIEW_AXIS = np.array([0.0, 0.0, -1.0])


def normalize_quaternion(quaternion: ArrayLike) -> np.ndarray:
    """Scale quaternions of shape (4,) to unit length.

    Raises:
        ValueError: The last dimension is not 4, or a quaternion is zero or not finite.
    """
    quaternion = np.asarray(quaternion, dtype=np.float64)
    if quaternion.shape[-1:] != (4,):
        raise ValueError("A quaternion has four values: x, y, z, w")
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if not np.isfinite(quaternion).all() or not norm.all():
        raise ValueError("Quaternions must be finite and nonzero")
    return quaternion / norm


def multiply_quaternions(first: ArrayLike, second: ArrayLike) -> np.ndarray:
    """Compose two rotations of shape (4,): the result applies ``second``, then ``first``."""
    ax, ay, az, aw = np.moveaxis(np.asarray(first, dtype=np.float64), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(second, dtype=np.float64), -1, 0)
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    )


def quaternion_to_matrix(quaternion: ArrayLike) -> np.ndarray:
    """Rotation matrices of shape (3, 3) for unit quaternions of shape (4,)."""
    x, y, z, w = np.moveaxis(np.asarray(quaternion, dtype=np.float64), -1, 0)
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    return np.stack([np.stack(row, axis=-1) for row in rows], axis=-2)


def quaternion_from_matrix(matrix: ArrayLike) -> np.ndarray:
    """Unit quaternions of shape (4,), with ``w >= 0``, for rotation matrices of shape (3, 3).

    A matrix that is only close to a rotation gives the nearest rotation.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = (
        [matrix[..., row, column] for column in range(3)] for row in range(3)
    )
    # The quaternion is the eigenvector of the largest eigenvalue of this symmetric matrix.
    rows = [
        [xx - yy - zz, yx + xy, zx + xz, zy - yz],
        [yx + xy, yy - xx - zz, zy + yz, xz - zx],
        [zx + xz, zy + yz, zz - xx - yy, yx - xy],
        [zy - yz, xz - zx, yx - xy, xx + yy + zz],
    ]
    symmetric = np.stack([np.stack(row, axis=-1) for row in rows], axis=-2)
    quaternion = np.linalg.eigh(symmetric)[1][..., :, -1]
    return np.where(quaternion[..., 3:] < 0, -quaternion, quaternion)


def rotate(rotation: ArrayLike, vector: ArrayLike) -> np.ndarray:
    """Turn vectors of shape (3,) by unit quaternions of shape (4,)."""
    rotation = np.asarray(rotation, dtype=np.float64)
    vector = np.asarray(vector, dtype=np.float64)
    axis, w = rotation[..., :3], rotation[..., 3:]
    cross = 2.0 * np.cross(axis, vector)
    return vector + w * cross + np.cross(axis, cross)


def ground_heading(rotation: ArrayLike) -> np.ndarray:
    """Planar yaw, in radians, of the direction a body or camera with this rotation looks in.

    A view straight up or down has no heading and the result is then meaningless.
    """
    view = rotate(rotation, _VIEW_AXIS)
    return np.arctan2(-view[..., 2], view[..., 0])


def body_rotation_from_yaw(yaw: ArrayLike) -> np.ndarray:
    """Level body rotations of shape (4,) whose planar heading is ``yaw`` radians."""
    half = (np.asarray(yaw, dtype=np.float64) - np.pi / 2.0) / 2.0
    zero = np.zeros_like(half)
    return np.stack([zero, np.sin(half), zero, np.cos(half)], axis=-1)


def planar_point_to_world(point: ArrayLike) -> np.ndarray:
    """World positions of shape (3,) of points ``(x, y, z)`` of the planar frame, in metres."""
    return np.asarray(point, dtype=np.float64) @ PLANAR_TO_WORLD.T


def planar_rotation_to_world(matrix: ArrayLike) -> np.ndarray:
    """Rotations of shape (4,) of frames given as matrices of shape (3, 3) in the planar frame.

    The columns of a matrix are the axes of a body, camera or link written in the planar frame.
    The result is the same frame's rotation in the world frame.

    Raises:
        ValueError: The columns are not orthonormal, or they are left-handed.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape[-2:] != (3, 3) or not np.allclose(
        matrix @ np.swapaxes(matrix, -1, -2), np.eye(3), atol=TOLERANCE
    ):
        raise ValueError("The axes of a frame are three orthonormal columns")
    if (np.linalg.det(matrix) < 0).any():
        raise ValueError("The axes of a frame are right-handed; these are a reflection")
    return quaternion_from_matrix(PLANAR_TO_WORLD @ matrix)


def camera_rotation_from_planar_axes(axes: ArrayLike) -> np.ndarray:
    """Camera rotations of shape (4,) from the form the evaluation describes a camera in.

    Args:
        axes: Shape (3, 3). The columns are the directions the camera looks in, of its left and
            of its top, written in the planar frame.

    Raises:
        ValueError: The columns are not orthonormal, or not these three directions in this
            order, as with the camera's right in place of its left.
    """
    forward, left, up = np.moveaxis(np.asarray(axes, dtype=np.float64), -1, 0)
    return planar_rotation_to_world(np.stack([-left, up, -forward], axis=-1))


def planar_to_world(
    x: ArrayLike, y: ArrayLike, yaw: ArrayLike, ground_height: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """World pose of a body standing at a planar pose.

    Args:
        x: Planar position, metres.
        y: Planar position, metres.
        yaw: Planar heading, radians.
        ground_height: World y of the ground under the body, metres.

    Returns:
        The ground point of the body, shape (3,), and its level rotation, shape (4,).
    """
    x, y, yaw, ground_height = np.broadcast_arrays(x, y, yaw, ground_height)
    position = planar_point_to_world(np.stack([x, y, ground_height], axis=-1))
    return position, body_rotation_from_yaw(yaw)


def world_to_planar(
    position: ArrayLike, rotation: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Planar ``(x, y, yaw)`` of a world position of shape (3,) and a rotation of shape (4,).

    The height is dropped, and so is any tilt of the rotation: ``yaw`` is its ground heading.
    """
    position = np.asarray(position, dtype=np.float64)
    return position[..., 0], -position[..., 2], ground_heading(rotation)
