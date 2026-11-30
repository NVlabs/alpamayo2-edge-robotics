# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configuration of Alpamayo 2 Edge for Robotics checkpoints."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from transformers import AutoConfig, PretrainedConfig

ACTION_NAMES = ("forward_m", "left_m", "yaw_rad")
"""One waypoint: metres forward and left of the body frame at prediction time, and the
heading change in radians (positive to the left)."""
ACTION_DIM = len(ACTION_NAMES)


def _as_config(config: PretrainedConfig | Mapping[str, Any] | None) -> PretrainedConfig | None:
    if config is None or isinstance(config, PretrainedConfig):
        return config
    return AutoConfig.for_model(**dict(config))


def _statistics(name: str, rows: Sequence[Sequence[float]] | None, count: int, default: float):
    """Check one row of per-channel statistics for each embodiment."""
    if rows is None:
        return [[default] * ACTION_DIM for _ in range(count)]
    rows = [[float(value) for value in row] for row in rows]
    if len(rows) != count or any(len(row) != ACTION_DIM for row in rows):
        raise ValueError(f"{name} needs {count} rows of {ACTION_DIM} values")
    if not all(math.isfinite(value) for row in rows for value in row):
        raise ValueError(f"{name} must be finite")
    return rows


class Alpamayo2EdgeRoboticsConfig(PretrainedConfig):
    """Cosmos3-Edge backbone with one waypoint expert shared by every embodiment.

    Args:
        vlm_config: Cosmos3-Edge configuration of the backbone.
        expert_config: Configuration of the expert's decoder, which has the backbone's
            depth and key/value head geometry.
        embodiment_names: Embodiments the checkpoint was trained on, in the order of their
            ids.
        action_interval_s: Seconds between consecutive waypoints for each embodiment. Zero
            marks waypoints that are spaced along the path and carry no clock.
        action_mean: Per-embodiment mean of each action channel.
        action_std: Per-embodiment standard deviation of each action channel.
        action_horizon: Number of waypoints in one prediction.
        pose_history_horizon: Number of past poses an embodiment with a clock can condition
            on. Zero disables the input.
        num_inference_steps: Euler steps of the flow-matching sampler.
        model_max_length: Longest prompt, in tokens, the checkpoint was trained on.
    """

    model_type = "alpamayo2_edge_robotics"
    sub_configs = {"vlm_config": AutoConfig, "expert_config": AutoConfig}

    def __init__(
        self,
        vlm_config: PretrainedConfig | Mapping[str, Any] | None = None,
        expert_config: PretrainedConfig | Mapping[str, Any] | None = None,
        embodiment_names: Sequence[str] = ("indoor",),
        action_interval_s: Sequence[float] | None = None,
        action_mean: Sequence[Sequence[float]] | None = None,
        action_std: Sequence[Sequence[float]] | None = None,
        action_horizon: int = 8,
        pose_history_horizon: int = 0,
        num_inference_steps: int = 10,
        model_max_length: int = 8192,
        dtype: str | torch.dtype = "bfloat16",
        **kwargs: Any,
    ) -> None:
        kwargs.pop("model_type", None)
        kwargs.pop("architectures", None)
        super().__init__(dtype=dtype, architectures=["Alpamayo2EdgeRobotics"], **kwargs)
        names = list(embodiment_names)
        if not names or len(set(names)) != len(names) or not all(isinstance(n, str) for n in names):
            raise ValueError("embodiment_names must be distinct names")
        intervals = [0.0] * len(names) if action_interval_s is None else list(action_interval_s)
        if len(intervals) != len(names) or not all(
            math.isfinite(interval) and interval >= 0 for interval in intervals
        ):
            raise ValueError("action_interval_s needs one finite non-negative value per embodiment")
        for name, value in (
            ("action_horizon", action_horizon),
            ("num_inference_steps", num_inference_steps),
            ("model_max_length", model_max_length),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(pose_history_horizon) is not int or pose_history_horizon < 0:
            raise ValueError("pose_history_horizon must be a non-negative integer")
        self.embodiment_names = names
        self.action_interval_s = [float(interval) for interval in intervals]
        self.action_mean = _statistics("action_mean", action_mean, len(names), 0.0)
        self.action_std = _statistics("action_std", action_std, len(names), 1.0)
        if any(value <= 0 for row in self.action_std for value in row):
            raise ValueError("action_std must be positive")
        self.action_horizon = action_horizon
        self.pose_history_horizon = pose_history_horizon
        self.num_inference_steps = num_inference_steps
        self.model_max_length = model_max_length
        self.vlm_config = _as_config(vlm_config)
        self.expert_config = _as_config(expert_config)
        self.set_dtype(dtype)

    @property
    def num_embodiments(self) -> int:
        return len(self.embodiment_names)

    def embodiment_id(self, name: str | None) -> int:
        """Return the id of a named embodiment, or of the only one when no name is given."""
        if name is None and self.num_embodiments == 1:
            return 0
        if name not in self.embodiment_names:
            raise ValueError(f"Unknown embodiment {name!r}; choose from {self.embodiment_names}")
        return self.embodiment_names.index(name)

    def set_dtype(self, dtype: str | torch.dtype | None = None) -> None:
        """Set the parameter dtype here and on the backbone and expert configurations."""
        dtype = dtype or self.dtype
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        self.dtype = dtype
        if self.vlm_config is not None:
            self.vlm_config.dtype = dtype
            self.vlm_config.text_config.dtype = dtype
            self.vlm_config.vision_config.dtype = dtype
        if self.expert_config is not None:
            self.expert_config.dtype = dtype


AutoConfig.register(Alpamayo2EdgeRoboticsConfig.model_type, Alpamayo2EdgeRoboticsConfig)
