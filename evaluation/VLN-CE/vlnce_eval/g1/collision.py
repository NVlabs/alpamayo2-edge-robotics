# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Non-foot collision at accepted 30 Hz poses, including the initial pose."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ._collision_geometry import distance, robot_geometry
from .scene_geometry import SceneTriangles, clip_triangles_z

SCENE_FRAME_VERSION = "accepted_navmesh_nonfoot_body_contact"
FAR_M, NEAR_M = 0.06, 0.04
ANKLES = {f"{side}_ankle_{joint}_link" for side in ("left", "right") for joint in ("pitch", "roll")}


def excluded_foot(model, gid: int) -> bool:
    """Exclude ankle pitch/roll bodies and their descendants, retaining knees and shins."""
    body = int(model.geom_bodyid[gid])
    while body:
        if model.body(body).name in ANKLES:
            return True
        body = int(model.body_parentid[body])
    return False


class BodyCollision:
    """Read the pinned collision body with source joints mapped by their exact names."""

    def __init__(self, model_xml: str | Path, *, pose_model_xml: str | Path | None = None) -> None:
        """Load body hulls once; the source model supplies the recorded joint order."""
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(model_xml))
        self.data = mujoco.MjData(self.model)
        self.hulls = {
            name: item
            for name, item in robot_geometry(self.model, mujoco).items()
            if not excluded_foot(self.model, item[0])
        }
        if pose_model_xml is None:
            source = self.model
        else:
            from .physics import load_model

            source = load_model(pose_model_xml)
        self.mapping = [
            (
                int(self.model.jnt_qposadr[j]),
                int(source.jnt_qposadr[source.joint(self.model.joint(j).name).id]),
            )
            for j in range(self.model.njnt)
            if self.model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
        ]
        self._scene_path = None

    def reset(self, scene_path: str | Path) -> None:
        """Clear samples and reuse the previous scene when possible."""
        if self._scene_path != str(scene_path):
            self.scene = SceneTriangles.load(scene_path)
            self._scene_path = str(scene_path)
        self.poses, self.floors = [], []
        self._report = None

    def observe(self, qpos: np.ndarray, floor_height: float) -> None:
        """Record an accepted full root attitude and 29-joint pose without grounding it."""
        self.poses.append(np.asarray(qpos, float).copy())
        self.floors.append(float(floor_height))
        self._report = None

    def _hull_gap(self, gid, vertices, triangles, centres, radii, bins, translation):
        vertices = (
            vertices @ self.data.geom_xmat[gid].reshape(3, 3).T
            + self.data.geom_xpos[gid]
            + translation
        )
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        centre = vertices.mean(axis=0)
        radius = float(np.linalg.norm(vertices - centre, axis=1).max())
        got = [
            ids[np.asarray(tree.query_ball_point(centre, radius + bound + FAR_M + 1e-9), np.int64)]
            for bound, ids, tree in bins
        ]
        near = np.sort(np.concatenate(got)) if got else np.zeros(0, np.int64)
        if self._varying_floor:
            candidates = triangles[near]
            bounds = np.maximum(
                np.maximum(candidates.min(axis=1) - hi, lo - candidates.max(axis=1)), 0.0
            )
            source = np.unique(self._clip_source_ids[near[np.linalg.norm(bounds, axis=1) < FAR_M]])
            triangles, _ = clip_triangles_z(
                self.scene.triangles[source], translation[2] + 0.05, translation[2] + 1.40
            )
            centres = triangles.mean(axis=1)
            radii = np.linalg.norm(triangles - centres[:, None], axis=2).max(axis=1)
            near = np.arange(len(triangles))
        lower = np.linalg.norm(centres[near] - centre, axis=1) - radius - radii[near]
        bounds = np.maximum(
            np.maximum(
                triangles[near].min(axis=1) - hi,
                lo - triangles[near].max(axis=1),
            ),
            0.0,
        )
        lower = np.maximum(lower, np.linalg.norm(bounds, axis=1))
        best = np.inf
        for j in np.argsort(lower):
            if lower[j] >= min(best, FAR_M):
                break
            best = min(best, distance(vertices, triangles[near[j]]))
            if best == 0.0:
                break
        return best

    def _measure(self) -> None:
        floors = np.asarray(self.floors)
        self._varying_floor = bool(np.any(floors != floors[0]))
        triangles, self._clip_source_ids = clip_triangles_z(
            self.scene.triangles, float(floors.min()) + 0.05, float(floors.max()) + 1.40
        )
        centres = triangles.mean(axis=1)
        radii = np.linalg.norm(triangles - centres[:, None], axis=2).max(axis=1)
        edges = [0.05]
        while edges[-1] < float(radii.max(initial=0.0)):
            edges.append(edges[-1] * 2.0)
        classes = np.searchsorted(np.asarray(edges), radii, side="left")
        bins = []
        for k in range(len(edges)):
            selected = np.nonzero(classes == k)[0].astype(np.int64)
            if len(selected):
                bins.append((float(radii[selected].max()), selected, cKDTree(centres[selected])))
        translation = np.array([0.0, 0.0, floors[0]])
        after = np.full(len(self.poses), NEAR_M)
        first_contact_geom: str | None = None
        for i, row in enumerate(self.poses):
            translation[2] = floors[i]
            q = self.model.qpos0.copy()
            q[:7] = row[:7]
            for target, source in self.mapping:
                q[target] = row[source]
            q[3:7] /= np.linalg.norm(q[3:7])
            self.data.qpos[:] = q
            self.mj.mj_kinematics(self.model, self.data)
            for name, (gid, vertices) in self.hulls.items():
                after[i] = min(
                    after[i],
                    self._hull_gap(gid, vertices, triangles, centres, radii, bins, translation),
                )
                if first_contact_geom is None and after[i] == 0.0:
                    first_contact_geom = name
        self.curves = {"after_feet_m": after}
        contact = after == 0.0
        self._report = dict(
            body_scene_frame=SCENE_FRAME_VERSION,
            body_floor_reference="per_frame_accepted_navmesh",
            body_collision_samples=len(after),
            body_first_contact_geom=first_contact_geom,
            body_true_collision=bool(contact.any()),
            body_collision_frames=int(contact.sum()),
            body_start_collision=bool(contact[0]),
            body_clearance_gt0=not bool(contact.any()),
        )

    def report(self) -> dict:
        """Compute strict contact at every accepted body pose."""
        if self._report is None:
            self._measure()
        return dict(self._report)
