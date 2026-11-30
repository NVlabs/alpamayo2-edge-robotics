# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The action expert: a decoder over noisy waypoints that reads the backbone's keys and values.

Module names match the ``expert.*`` entries of the checkpoint.
"""

from dataclasses import dataclass

import torch
from torch import nn
from transformers import AutoModel

from alpamayo2_edge_robotics.config import ACTION_DIM, Alpamayo2EdgeRoboticsConfig

POSE_FEATURES = 3 + 3 + 1 + 1
"""A past pose as the expert sees it: x, y and yaw, their three validity flags, seconds
before the image, and the validity flag of that time."""


@dataclass
class ActionInputs:
    """What the expert conditions on besides the backbone, for a batch of B observations.

    Attributes:
        embodiment_id: (B,) ids in the order of the checkpoint's embodiment names.
        action_interval_s: (B,) seconds between waypoints; zero for waypoints without a clock.
        pose_history: (B, K, 3) past poses in the body frame at image time, oldest first:
            metres forward, metres left and yaw in radians. K is the checkpoint's
            ``pose_history_horizon``.
        pose_history_mask: (B, K, 3) which pose values were measured.
        pose_history_time_s: (B, K) seconds relative to the image, at most zero.
        pose_history_time_mask: (B, K) which times are known.
    """

    embodiment_id: torch.Tensor
    action_interval_s: torch.Tensor
    pose_history: torch.Tensor
    pose_history_mask: torch.Tensor
    pose_history_time_s: torch.Tensor
    pose_history_time_mask: torch.Tensor

    def to(self, device: torch.device | str) -> "ActionInputs":
        return ActionInputs(**{name: value.to(device) for name, value in vars(self).items()})

    def validate(self, config: Alpamayo2EdgeRoboticsConfig) -> None:
        """Check shapes, dtypes and ranges against the checkpoint."""
        batch = self.embodiment_id.shape[0]
        poses = (batch, config.pose_history_horizon)
        expected = {
            "embodiment_id": ((batch,), torch.long),
            "action_interval_s": ((batch,), torch.float32),
            "pose_history": ((*poses, 3), torch.float32),
            "pose_history_mask": ((*poses, 3), torch.bool),
            "pose_history_time_s": (poses, torch.float32),
            "pose_history_time_mask": (poses, torch.bool),
        }
        for name, (shape, dtype) in expected.items():
            value = getattr(self, name)
            if tuple(value.shape) != shape or value.dtype != dtype:
                raise ValueError(
                    f"{name} must be {dtype} of shape {shape}; "
                    f"got {value.dtype} {tuple(value.shape)}"
                )
        if ((self.embodiment_id < 0) | (self.embodiment_id >= config.num_embodiments)).any():
            raise ValueError(f"embodiment_id must be in [0, {config.num_embodiments})")
        interval = self.action_interval_s
        if not torch.isfinite(interval).all() or (interval < 0).any():
            raise ValueError("action_interval_s must be finite and non-negative")
        if not torch.isfinite(self.pose_history[self.pose_history_mask]).all():
            raise ValueError("Measured pose history must be finite")
        times = self.pose_history_time_s[self.pose_history_time_mask]
        if not torch.isfinite(times).all() or (times > 0).any():
            raise ValueError("Known pose history times must be finite and at most zero")


class ActionInputProjection(nn.Module):
    """Embed noisy waypoints with the flow time, the embodiment and its waypoint interval."""

    def __init__(self, config: Alpamayo2EdgeRoboticsConfig, hidden_size: int) -> None:
        super().__init__()
        self.embodiment_embedding = nn.Embedding(config.num_embodiments, hidden_size)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )
        # The released embodiments have no proprioceptive state; the projection of the empty
        # state is part of the trained embedding.
        self.state_proj = nn.Linear(1, hidden_size)
        self.dt_proj = nn.Linear(1, hidden_size)
        # Each waypoint token holds the noisy channels, then one flag per channel for "used
        # by the embodiment", one per channel for "to be sampled" and one for "inside the
        # horizon".
        self.token_proj = nn.Linear(ACTION_DIM * 3 + 1, hidden_size)
        self.out_norm = nn.LayerNorm(hidden_size)
        self.history_proj = None
        if config.pose_history_horizon:
            self.history_proj = nn.Sequential(
                nn.Linear(POSE_FEATURES, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
            )

    def forward(
        self, noisy_actions: torch.Tensor, flow_time: torch.Tensor, inputs: ActionInputs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed one denoising step.

        Args:
            noisy_actions: (B, H, 3) normalized waypoints.
            flow_time: (B, 1, 1) position between noise (0) and data (1).
            inputs: Conditioning of the batch.

        Returns:
            (B, K + H, hidden) embeddings, the K pose slots first, and a (B, K + H) mask of
            the slots in use. Every waypoint slot is in use; a pose slot only if measured.
        """
        batch, horizon, _ = noisy_actions.shape
        dtype = self.token_proj.weight.dtype
        # Inference predicts every channel of every waypoint, so all flags are set.
        flags = noisy_actions.new_ones(batch, horizon, ACTION_DIM * 2 + 1)
        hidden = self.token_proj(torch.cat([noisy_actions, flags], dim=-1).to(dtype))
        hidden = hidden + self.time_mlp(flow_time.expand(batch, horizon, 1).to(dtype))
        hidden = hidden + self.embodiment_embedding(inputs.embodiment_id)[:, None, :]
        hidden = hidden + self.state_proj(noisy_actions.new_zeros(batch, 1).to(dtype))[:, None, :]
        interval = inputs.action_interval_s[:, None]
        timed = (interval > 0).to(dtype)
        hidden = hidden + (self.dt_proj(interval.to(dtype)) * timed)[:, None, :]
        actions = self.out_norm(hidden).to(dtype)
        in_use = torch.ones(batch, horizon, dtype=torch.bool, device=actions.device)
        if self.history_proj is None:
            return actions, in_use
        measured = inputs.pose_history_mask.any(dim=-1)
        features = torch.cat(
            [
                inputs.pose_history.masked_fill(~inputs.pose_history_mask, 0),
                inputs.pose_history_mask.float(),
                inputs.pose_history_time_s.masked_fill(~inputs.pose_history_time_mask, 0)[
                    ..., None
                ],
                inputs.pose_history_time_mask[..., None].float(),
            ],
            dim=-1,
        )
        poses = actions.new_zeros(*measured.shape, actions.shape[-1])
        poses[measured] = self.history_proj(features[measured].to(dtype))
        return torch.cat([poses, actions], dim=1), torch.cat([measured, in_use], dim=1)


class ActionExpert(nn.Module):
    """Decoder that turns noisy waypoints into flow velocities in normalized action units."""

    def __init__(self, config: Alpamayo2EdgeRoboticsConfig) -> None:
        super().__init__()
        self.config = config
        self.expert = AutoModel.from_config(config.expert_config, dtype=config.dtype)
        # Waypoints enter through action_in_proj; the decoder's token embedding is unused
        # and absent from the checkpoint.
        del self.expert.embed_tokens
        hidden_size = self.expert.config.hidden_size
        self.action_in_proj = ActionInputProjection(config, hidden_size).to(config.dtype)
        self.action_out_proj = nn.Linear(hidden_size, ACTION_DIM).to(config.dtype)

    def denormalize(self, actions: torch.Tensor, embodiment_id: torch.Tensor) -> torch.Tensor:
        """Convert (B, H, 3) normalized waypoints to metres and radians."""
        mean = torch.tensor(self.config.action_mean, dtype=actions.dtype, device=actions.device)
        std = torch.tensor(self.config.action_std, dtype=actions.dtype, device=actions.device)
        return actions * std[embodiment_id][:, None, :] + mean[embodiment_id][:, None, :]
