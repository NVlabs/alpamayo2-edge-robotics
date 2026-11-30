# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How often the scene stopped the walking body."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from vlnce_eval.runner.extra_measures import EpisodeInfo, ExtraMeasure, GaitFrame, register


@register
class BlockedFrames(ExtraMeasure):
    """Gait frames (1/30 s each) of an episode in which the scene's navmesh stopped the G1
    short of where its gait went: the sum of ``blocked_frames`` over the episode's rows of
    ``decisions.jsonl``. The discrete agent of benchmark mode has no gait, so its number is 0.
    """

    name = "blocked_frames"
    unit = "frames"
    combine = "mean"

    def reset(self, step: Mapping[str, Any], episode: EpisodeInfo) -> None:
        self._frames = 0

    def gait_frame(self, frame: GaitFrame) -> None:
        self._frames += frame.blocked

    def result(self) -> float:
        return float(self._frames)
