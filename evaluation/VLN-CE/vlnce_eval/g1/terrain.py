# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Classify terrain from recorded navmesh heights and MP3D floor metadata."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

TERRAIN_RULE = "accepted_navmesh_stairs_cross_floor"
SAMPLE_M = 0.05


def resample_route(route):
    """Sample actual travelled polyline arc, retaining a stationary initial pose."""
    route = np.asarray(route, dtype=float)
    if route.ndim != 2 or route.shape[1] != 3 or not len(route) or not np.isfinite(route).all():
        raise ValueError("terrain route must be finite (x, y, storey_hint) points")
    lengths = np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1)
    keep = np.r_[True, (lengths > 1e-10) | (np.abs(np.diff(route[:, 2])) > 1e-6)]
    route = route[keep]
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1))]
    # Preserve an in-place storey jump as two samples instead of hiding it in interp.
    if len(route) == 1 or arc[-1] == 0:
        return route.copy(), arc
    # Original vertices preserve height extrema between the regular 5 cm samples.
    stations = np.unique(np.r_[np.arange(0.0, arc[-1], SAMPLE_M), arc])
    sampled = np.column_stack([np.interp(stations, arc, route[:, i]) for i in range(3)])
    jumps = np.flatnonzero(np.diff(arc) == 0)
    if len(jumps):
        # interp selects one side of a repeated station; retain both in route order.
        regular = ~np.isin(stations, arc[jumps])
        endpoints = np.unique(np.r_[jumps, jumps + 1])
        sampled = np.concatenate([sampled[regular], route[endpoints]])
        stations = np.r_[stations[regular], arc[endpoints]]
        order = np.argsort(stations, kind="stable")
        sampled, stations = sampled[order], stations[order]
    return sampled, stations


class TerrainRule:
    """Classify navmesh stair flights and start/end storeys.

    Args:
        scene_path: GLB path; its sibling MP3D .house supplies floor/region bounds.
    """

    def __init__(self, scene_path: str | Path | None = None):
        self.levels = []
        self.regions = []
        if scene_path:
            house = Path(scene_path).with_suffix(".house")
            if house.is_file():
                for line in house.open():
                    fields = line.split()
                    if fields and fields[0] == "L" and len(fields) >= 13:
                        self.levels.append((int(fields[1]), float(fields[9])))
                    elif fields and fields[0] == "R" and len(fields) >= 15:
                        # MP3D documented R: index,level,0,0,label,xyz,bboxxyzxyz.
                        self.regions.append((int(fields[2]), *[float(x) for x in fields[9:15]]))

    def _level(self, point: Sequence[float]) -> int | None:
        """Resolve a region floor, then nearest floor; return None without house metadata."""
        x, y, h = map(float, point)
        matches = [
            r
            for r in self.regions
            if r[1] - 1e-5 <= x <= r[4] + 1e-5
            and r[2] - 1e-5 <= y <= r[5] + 1e-5
            and r[3] - 0.5 <= h <= r[6] + 0.5
            and r[0] >= 0
        ]
        if matches:
            return min(matches, key=lambda r: abs(h - r[3]))[0]
        if self.levels:
            return min(self.levels, key=lambda r: abs(h - r[1]))[0]
        return None

    def measure(self, route: Sequence[Sequence[float]] | np.ndarray) -> dict[str, Any]:
        """Classify a route of scene x/y and recorded Habitat/navmesh feet heights."""
        route = np.asarray(route, dtype=float)
        points, _ = resample_route(route)
        nav = points[:, 2]
        # Same-direction flights include their flat treads. A genuine vertical
        # reversal over the 5cm flight-reversal hysteresis starts the opposite flight.
        base = peak = lowest = float(nav[0])
        direction = 0
        max_flight = 0.0
        for h in nav[1:]:
            h = float(h)
            if direction == 0:
                if h > base + 1e-6:
                    direction = 1
                    peak = h
                elif h < base - 1e-6:
                    direction = -1
                    lowest = h
            elif direction > 0:
                peak = max(peak, h)
                max_flight = max(max_flight, peak - base)
                if peak - h > 0.05 + 1e-6:
                    base = peak
                    lowest = h
                    direction = -1
            else:
                lowest = min(lowest, h)
                max_flight = max(max_flight, base - lowest)
                if h - lowest > 0.05 + 1e-6:
                    base = lowest
                    peak = h
                    direction = 1
        if direction > 0:
            max_flight = max(max_flight, peak - base)
        elif direction < 0:
            max_flight = max(max_flight, base - lowest)
        stairs = max_flight > 0.5 + 1e-6
        # Compare floor labels only at the actual path endpoints.
        start_level, end_level = self._level(route[0]), self._level(route[-1])
        semantic_levels = start_level is not None and end_level is not None
        cross = (
            (start_level != end_level)
            if semantic_levels
            else abs(float(route[-1, 2] - route[0, 2])) >= 1.5 - 1e-6
        )
        return dict(
            terrain_rule=TERRAIN_RULE,
            terrain_judged=True,
            terrain_violation=bool(stairs or cross),
            terrain_stairs=bool(stairs),
            terrain_cross_floor=bool(cross),
        )


def corrected_success(official_success, terrain, fallen=False):
    """Retain official SR and require a completed terrain classification."""
    return bool(
        official_success
        and not fallen
        and terrain.get("terrain_judged", False)
        and not terrain.get("terrain_violation", False)
    )
