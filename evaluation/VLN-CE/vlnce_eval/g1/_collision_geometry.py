# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convex body-hull sampling and GJK distance primitives."""

import itertools

import numpy as np

SUBSETS = {
    n: [c for k in range(1, n + 1) for c in itertools.combinations(range(n), k)]
    for n in (1, 2, 3, 4)
}


def _closest(S):
    """Return the point of conv(S) nearest the origin and its carrying sub-simplex.

    S has shape (k, 3), with k <= 4.
    """
    best, keep, bd = None, None, np.inf
    for idx in SUBSETS[len(S)]:
        P = S[list(idx)]
        if len(idx) == 1:
            x, ok = P[0], True
        else:
            E = (P[1:] - P[0]).T  # (3, k - 1)
            G = E.T @ E
            try:
                lam = np.linalg.solve(G, -E.T @ P[0])
            except np.linalg.LinAlgError:
                continue
            w = np.r_[1.0 - lam.sum(), lam]
            ok = bool((w >= -1e-12).all())
            x = w @ P
        if ok:
            d = float(x @ x)
            if d < bd - 1e-18:
                best, keep, bd = x, idx, d
    return best, keep


def distance(A, B, tol=1e-7, iters=80):
    """Compute the unchanged GJK distance between convex vertex sets."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    sup = lambda d: A[int(np.argmax(A @ d))] - B[int(np.argmin(B @ d))]  # noqa: E731
    v = A[0] - B[0]
    S = v[None, :]
    for _ in range(iters):
        vv = float(v @ v)
        if vv < 1e-18:
            return 0.0
        w = sup(-v)
        if vv - float(v @ w) <= tol * max(
            np.sqrt(vv), 1e-12
        ):  # no support point closer along -v: v is the closest point
            return float(np.sqrt(vv))
        S = np.vstack((S, w))
        v, keep = _closest(S)
        if v is None:
            return 0.0
        if len(keep) == 4:  # a tetrahedron that carries the origin in its interior
            return 0.0
        S = S[list(keep)]
    return float(np.sqrt(v @ v))


def primitive_points(kind, size):
    """Sample the pinned G1 spheres and cylinders at the fixed hull resolution."""
    s = np.asarray(size, float)
    theta = np.linspace(0.0, 2 * np.pi, 32, endpoint=False)
    if kind == "cylinder":
        return np.array(
            [[s[0] * np.cos(a), s[0] * np.sin(a), z] for z in (-s[1], s[1]) for a in theta]
        )
    phi = np.linspace(-np.pi / 2, np.pi / 2, 17)
    p = np.array(
        [[np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)] for b in phi for a in theta]
    )
    if kind == "sphere":
        return p * s[0]
    raise ValueError("UNSUPPORTED_ROBOT_GEOM " + kind)


def robot_geometry(model, mj):
    """Construct the same convex hull for every collision-enabled pelvis geometry."""
    from scipy.spatial import ConvexHull

    hulls = {}
    for gid in range(model.ngeom):
        bid = int(model.geom_bodyid[gid])
        if model.body_rootid[bid] != model.body("pelvis").id or not (
            model.geom_contype[gid] or model.geom_conaffinity[gid]
        ):
            continue
        if model.geom_type[gid] == mj.mjtGeom.mjGEOM_MESH:
            mid = int(model.geom_dataid[gid])
            start, count = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            vertices = np.asarray(model.mesh_vert[start : start + count], float)
        else:
            kind = mj.mjtGeom(int(model.geom_type[gid])).name.removeprefix("mjGEOM_").lower()
            vertices = primitive_points(kind, model.geom_size[gid])
        chosen = ConvexHull(vertices).vertices
        hulls[model.geom(gid).name or f"geom_{gid}"] = (gid, vertices[chosen])
    return hulls
