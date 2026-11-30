# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Episode limits of the evaluation and its no-progress rule on the geodesic distance.

The step caps and the no-progress rule are this evaluation's own: the official VLN-CE protocol
caps an episode at 500 steps and has no such rule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

STEP_CAPS = {"r2r": 200, "rxr": 300}
EXPECTED_EPISODES = {"r2r": 1839, "rxr": 3669}
NO_PROGRESS_EPSILON_M = 1e-3
NO_PROGRESS_COUNT_GT = 5


@dataclass
class NoProgressGuard:
    """Count unchanged distances once per moving decision; ``update`` returns ``True`` at the
    sixth repeat, which ends the episode. The caller issues no STOP then, so an episode that
    this rule ends never scores as a success.
    """

    last_distance: float = math.inf
    count: int = 0

    def update(self, distance: float) -> bool:
        if abs(distance - self.last_distance) < NO_PROGRESS_EPSILON_M:
            self.count += 1
        else:
            self.count = 0
            self.last_distance = distance
        return self.count > NO_PROGRESS_COUNT_GT
