# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""History selection: which of the recorded observations a policy call receives."""

from __future__ import annotations

import numpy as np


def history_indices(step_id: int) -> list[int]:
    """Return the steps a prompt shows: this one and up to seven spread evenly before it."""
    if isinstance(step_id, bool) or not isinstance(step_id, int) or step_id < 0:
        raise ValueError("step_id must be a nonnegative integer")
    count = min(step_id + 1, 8)
    if count == 1:
        return [step_id]
    return np.unique(np.linspace(0, step_id - 1, count - 1, dtype=np.int32)).tolist() + [step_id]
