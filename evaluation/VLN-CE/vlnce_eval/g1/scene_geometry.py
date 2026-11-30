# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MP3D scene triangles and the unchanged body-height clipping."""

import numpy as np
import trimesh

MP3D_ASSET_TO_HABITAT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
HABITAT_TO_SCENE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def load_triangles(path, rotation=None):
    """Load node transforms without merging vertices or decoding materials."""
    # Open the simulator's path before trimesh normalizes away any `..` components.
    with open(path, "rb") as stream:
        scene = trimesh.load_scene(
            stream, file_type="glb", process=False, skip_materials=True, merge_primitives=True
        )
    # Trimesh visits MP3D roots as a stack; restore the source geometry order.
    triangles = np.concatenate([mesh.triangles for mesh in reversed(scene.dump())])
    return triangles if rotation is None else triangles @ np.asarray(rotation, float).T


class SceneTriangles:
    """Unclipped true scene geometry, shared by collision and terrain."""

    def __init__(self, triangles):
        self.triangles = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)

    @classmethod
    def load(cls, path):
        """Read GLB triangles in the z-up frame used by the body."""
        rotation = HABITAT_TO_SCENE @ MP3D_ASSET_TO_HABITAT
        return cls(load_triangles(path, rotation))


def clip_triangles_z(triangles, low, high):
    """Clip the TRUE scene triangles to the body band; retain source face IDs."""
    t = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    if not np.isfinite(t).all() or not np.isfinite([low, high]).all() or low >= high:
        raise ValueError("INVALID_SCENE_TRIANGLES_OR_BAND")
    lo, hi = t[:, :, 2].min(axis=1), t[:, :, 2].max(axis=1)
    inside = (lo >= low) & (hi <= high)
    rows, ids = [t[inside]], [np.flatnonzero(inside)]
    extra, source = [], []
    for index in np.flatnonzero((hi >= low) & (lo <= high) & ~inside):
        polygon = list(t[index])
        for z, above in ((low, True), (high, False)):
            out = []
            for a, b in zip(polygon, polygon[1:] + polygon[:1]):
                ia = a[2] >= z if above else a[2] <= z
                ib = b[2] >= z if above else b[2] <= z
                if ia:
                    out.append(a)
                if ia != ib:
                    p = a + (z - a[2]) / (b[2] - a[2]) * (b - a)
                    p[2] = z
                    out.append(p)
            polygon = out
            if not polygon:
                break
        for k in range(1, len(polygon) - 1):
            extra.append([polygon[0], polygon[k], polygon[k + 1]])
            source.append(index)
    if extra:
        rows.append(np.asarray(extra))
        ids.append(np.asarray(source, np.int64))
    return np.concatenate(rows), np.concatenate(ids)
