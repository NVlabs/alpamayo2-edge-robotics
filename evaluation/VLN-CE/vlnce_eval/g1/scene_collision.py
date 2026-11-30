# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional MuJoCo contacts against the height-band raster and box cover.

Triangles intersecting the initial floor + [0.05, 1.30] m band occupy every
2.5 cm XY cell they touch. Greedy rectangles are extruded through that band.
This is a 2.5D obstacle approximation, not an exact 3D mesh simulation.
"""

from functools import lru_cache

import numpy as np

from .physics import PHYSICS_STEP_S, SimulatedBody, load_model
from .scene_geometry import SceneTriangles, clip_triangles_z

RESOLUTION_M = 0.025
BODY_BAND_M = (0.05, 1.30)


def _triangle_cells(triangle, origin, shape):
    """Return row/column cells intersecting a projected triangle, including edges."""
    low = np.maximum(np.floor((triangle.min(axis=0) - origin) / RESOLUTION_M - 1e-10), 0)
    high = np.minimum(
        np.floor((triangle.max(axis=0) - origin) / RESOLUTION_M + 1e-10),
        [shape[1] - 1, shape[0] - 1],
    )
    if np.any(low > high):
        return np.empty((0, 2), np.int64)
    low, high = low.astype(int), high.astype(int)
    yy, xx = np.mgrid[low[1] : high[1] + 1, low[0] : high[0] + 1]
    cells = np.c_[yy.ravel(), xx.ravel()]
    centres = origin + (cells[:, ::-1] + 0.5) * RESOLUTION_M
    edge = np.roll(triangle, -1, axis=0) - triangle
    keep = np.ones(len(cells), bool)
    for axis in np.vstack([np.eye(2), np.c_[-edge[:, 1], edge[:, 0]]]):
        norm = np.linalg.norm(axis)
        if norm < 1e-20:
            continue
        projected, middle = triangle @ axis, centres @ axis
        half = RESOLUTION_M * 0.5 * np.abs(axis).sum()
        epsilon = 1e-12 * max(1.0, float(norm))
        keep &= (middle + half >= projected.min() - epsilon) & (
            middle - half <= projected.max() + epsilon
        )
    return cells[keep]


def scene_boxes(scene_path, floor_height):
    """Build the height-band raster/greedy cover as (N, 6) centre/half-size boxes."""
    triangles = SceneTriangles.load(scene_path).triangles
    origin = np.floor(triangles[:, :, :2].min(axis=(0, 1)) / RESOLUTION_M) * RESOLUTION_M
    origin -= RESOLUTION_M
    extent = np.ceil((triangles[:, :, :2].max(axis=(0, 1)) - origin) / RESOLUTION_M).astype(int)
    occupied = np.zeros(tuple((extent + 1)[::-1]), bool)
    clipped, _ = clip_triangles_z(triangles, *(floor_height + z for z in BODY_BAND_M))
    for triangle in clipped:
        cells = _triangle_cells(triangle[:, :2], origin, occupied.shape)
        occupied[cells[:, 0], cells[:, 1]] = True
    boxes = []
    for row in range(occupied.shape[0]):
        col = 0
        while col < occupied.shape[1]:
            starts = np.flatnonzero(occupied[row, col:])
            if not len(starts):
                break
            left = col + int(starts[0])
            ends = np.flatnonzero(~occupied[row, left:])
            right = left + int(ends[0]) if len(ends) else occupied.shape[1]
            bottom = row + 1
            while bottom < occupied.shape[0] and occupied[bottom, left:right].all():
                bottom += 1
            occupied[row:bottom, left:right] = False
            boxes.append(
                [
                    origin[0] + (left + right) * RESOLUTION_M / 2,
                    origin[1] + (row + bottom) * RESOLUTION_M / 2,
                    floor_height + sum(BODY_BAND_M) / 2 - floor_height,
                    (right - left) * RESOLUTION_M / 2,
                    (bottom - row) * RESOLUTION_M / 2,
                    (BODY_BAND_M[1] - BODY_BAND_M[0]) / 2,
                ]
            )
            col = right
    return np.asarray(boxes, float).reshape(-1, 6)


@lru_cache(maxsize=4)
def _scene_model(model_xml, scene_path, floor_height):
    """Compile a robot and scene once per scene/floor setting."""
    return load_model(model_xml, scene_boxes(scene_path, floor_height))


class SceneBody(SimulatedBody):
    """Run the published SONIC body with native static-scene contact forces."""

    def __init__(self, planner, tracker, model_xml, x, y, yaw, scene_path, floor_height):
        """Place the robot with its original foot primitives, then enable scene hulls."""
        import mujoco

        model = _scene_model(str(model_xml), str(scene_path), float(floor_height))
        self._mesh_geoms = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
        self._boxes = set(np.flatnonzero(model.geom_contype == 2))
        self._native_tick = self._events = 0
        self._last_contact_tick = -100000
        self._restore_meshes = True
        # Initial floor placement uses the original foot primitives, not mesh bounds.
        model.geom_contype[self._mesh_geoms] = 0
        super().__init__(planner, tracker, model, x, y, yaw)

    def _tick(self, at_s):
        """Restore mesh contacts after the original initial foot placement."""
        if self._restore_meshes:
            self._model.geom_contype[self._mesh_geoms] = 4
            self._mujoco.mj_forward(self._model, self._data)
            self._restore_meshes = False
        super()._tick(at_s)

    def _physics_step(self):
        """Observe scene contacts at the solver's native 200 Hz rate."""
        super()._physics_step()
        self._native_tick += 1
        for contact in self._data.contact:
            a, b = int(contact.geom1), int(contact.geom2)
            if contact.dist > 0 or (a not in self._boxes and b not in self._boxes):
                continue
            robot = b if a in self._boxes else a
            if self._model.geom_bodyid[robot] != 0:
                self._events += 1
                self._last_contact_tick = self._native_tick

    @property
    def scene_contact_recent(self):
        """Whether a native scene contact occurred within the preceding second."""
        return (self._native_tick - self._last_contact_tick) * PHYSICS_STEP_S <= 1.0

    @property
    def scene_contact_events(self):
        """Native robot-scene contact pairs since the episode began, including feet."""
        return self._events
