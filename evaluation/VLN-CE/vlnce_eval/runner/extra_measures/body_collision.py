# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strict body collision and terrain success, from accepted 30 Hz poses."""

from __future__ import annotations

import gzip
import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from vlnce_eval.runner.extra_measures import EpisodeInfo, ExtraMeasure, GaitFrame, register

TRACE_FILE = "body_collision.poses.jsonl.gz"
BODY_MODEL = Path(__file__).resolve().parents[3] / "assets/g1_collision/collision_body.xml"


@register
class BodyCollision(ExtraMeasure):
    """Compute the pinned geometry at episode end; aggregate through the runner."""

    name, unit, combine = "body_collision", "fraction", "mean"

    def reset(self, step: Mapping[str, Any], episode: EpisodeInfo) -> None:
        """Record the initial pose in the episode directory."""
        if step.get("scene_collision_enabled", False):
            raise ValueError("native scene physics uses a separate height convention")
        previous = getattr(self, "_stream", None)
        if previous is not None:
            previous.close()
        output_dir = episode.out_dir
        path = output_dir / TRACE_FILE
        if path.exists():
            path.rename(output_dir / f"{TRACE_FILE}.previous_{time.time_ns()}")
        self._stream = gzip.open(path, "xt", encoding="utf-8")
        self._scene_path, self.samples = str(episode.scene_path), 0
        self._write(step["body_qpos"], step["world_position"])

    def _write(self, qpos: np.ndarray, feet: np.ndarray) -> None:
        row = dict(
            frame=self.samples, qpos=np.asarray(qpos).tolist(), feet=np.asarray(feet).tolist()
        )
        if self.samples == 0:
            row.update(scene_path=self._scene_path, sample_hz=30)
        self._stream.write(json.dumps(row) + "\n")
        self.samples += 1

    def gait_frame(self, frame: GaitFrame) -> None:
        """Record the accepted root attitude, 29 joints and world ground point."""
        self._write(frame.body_pose, frame.world_position)

    def result(self) -> float:
        """Finish the current trace and compute collision and terrain on the CPU."""
        from vlnce_eval.g1.collision import BodyCollision as Geometry
        from vlnce_eval.g1.terrain import TerrainRule
        from vlnce_eval.runner.cli import G1_MODEL

        self._stream.close()
        if not hasattr(self, "_reader"):
            self._reader = Geometry(BODY_MODEL, pose_model_xml=G1_MODEL)
        self._reader.reset(self._scene_path)
        route = []
        with gzip.open(self._stream.name, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                floor = row["feet"][1]
                self._reader.observe(row["qpos"], floor)
                route.append([*row["qpos"][:2], floor])
        self.report = TerrainRule(self._scene_path).measure(route) | self._reader.report()
        self.report["body_min_distance_m"] = float(self._reader.curves["after_feet_m"].min())
        return float(self.report["body_clearance_gt0"])


def update_metrics(metrics: dict, measures) -> None:
    """Combine official success/fall with the measured path before metrics.json is written."""
    from vlnce_eval.g1.terrain import corrected_success

    for measure in measures:
        if isinstance(measure, BodyCollision):
            report = measure.report
            report["success_terrain"] = corrected_success(
                metrics["success"], report, metrics["stop_reason"] == "fall"
            )
            report["success_no_collision"] = (
                report["success_terrain"] and report["body_clearance_gt0"]
            )
            metrics["body_collision"] = report
            metrics["extra_measures"][measure.name] = float(report["success_no_collision"])
