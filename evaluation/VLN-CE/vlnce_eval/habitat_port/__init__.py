# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""habitat-lab 0.2.4 side of the evaluation: the VLN-CE measures and the RxR loader ported from
the official code, the task configs with the camera, and the environment wrapper.

Importing the package registers the measures and the dataset class in habitat's registry and
their structured configs in hydra's ``ConfigStore``, which ``build_config`` needs before it
composes a yaml from ``vlnce_eval/configs``. Everything here needs the habitat interpreter.
"""

from vlnce_eval.habitat_port import datasets, measures
from vlnce_eval.habitat_port.config import (
    CAMERA,
    DEFAULT_MAX_EPISODE_STEPS,
    DEFAULT_SUCCESS_DISTANCE_M,
    TASKS,
    build_config,
    protocol_summary,
)
from vlnce_eval.habitat_port.env import VlnceEnv

__all__ = [
    "CAMERA",
    "DEFAULT_MAX_EPISODE_STEPS",
    "DEFAULT_SUCCESS_DISTANCE_M",
    "TASKS",
    "VlnceEnv",
    "build_config",
    "datasets",
    "measures",
    "protocol_summary",
]
