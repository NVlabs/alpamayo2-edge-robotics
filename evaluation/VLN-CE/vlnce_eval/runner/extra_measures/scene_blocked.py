# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Episodes in which a physical scene obstacle held the walking robot."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping

import numpy as np

from vlnce_eval.runner.extra_measures import EpisodeInfo, ExtraMeasure, GaitFrame, register


@register
class SceneBlocked(ExtraMeasure):
    """Stay within 6 cm of the walking second's start and recently touch the scene.

    One second is the last 30 walking frames. Every partial sum of their displacement
    vectors must stay under 6 cm, and the body must have touched the scene within the last
    simulated second. Turning on the spot and waiting are skipped with whatever they move
    the body, so the walking second may span several predictions. A blocked episode may
    eventually arrive. Without scene physics this measure is unavailable.
    """

    name = "scene_blocked"
    unit = "episodes"
    combine = "sum"

    def reset(self, step: Mapping[str, object], episode: EpisodeInfo) -> None:
        """Reset the episode's walking window and sticky result."""
        self._enabled = bool(step.get("scene_collision_enabled", False))
        self._previous = np.array(step["body_qpos"][:2], copy=True) if self._enabled else None
        self._walked = deque(maxlen=30)
        self._blocked = False

    def gait_frame(self, frame: GaitFrame) -> None:
        """Consume one 30 Hz frame without calling the simulator."""
        if not self._enabled:
            return
        position = np.array(frame.body_pose[:2], copy=True)
        if frame.walking:
            self._walked.append(position - self._previous)
            if len(self._walked) == 30 and frame.scene_contact_recent:
                travelled = np.linalg.norm(np.cumsum(self._walked, axis=0), axis=1)
                self._blocked |= travelled.max() < 0.06
        self._previous = position

    def result(self) -> float:
        """One if ever blocked, zero otherwise; unavailable outside scene physics."""
        return float(self._blocked) if self._enabled else math.nan
