# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Alpamayo 2 Edge for Robotics: a Cosmos3-Edge backbone and a waypoint flow-matching expert."""

from collections.abc import Mapping

import torch
from transformers import AutoModel, Cosmos3EdgeForConditionalGeneration, PreTrainedModel

from alpamayo2_edge_robotics.config import ACTION_DIM, Alpamayo2EdgeRoboticsConfig
from alpamayo2_edge_robotics.models.expert import ActionExpert, ActionInputs
from alpamayo2_edge_robotics.models.joint_attention import (
    ATTENTION,
    PrefixCache,
    decode_with_prefix,
    encode_prefix,
)


def _cumulative_lengths(in_use: torch.Tensor) -> torch.Tensor:
    """Return the row boundaries of the tokens a (B, L) mask keeps when packed row by row."""
    cu_seqlens = torch.zeros(in_use.shape[0] + 1, dtype=torch.int32, device=in_use.device)
    cu_seqlens[1:] = in_use.sum(dim=1).cumsum(0)
    return cu_seqlens


class Alpamayo2EdgeRobotics(PreTrainedModel):
    """Predict waypoints from camera images and an instruction.

    The backbone reads the prompt once. The expert then integrates a flow from Gaussian
    noise to waypoints, attending to the backbone's keys and values at every depth.
    ``vlm`` and ``expert`` keep the module names of the checkpoint.
    """

    config_class = Alpamayo2EdgeRoboticsConfig
    _supports_flash_attn = True
    _supports_sdpa = True

    def __init__(self, config: Alpamayo2EdgeRoboticsConfig) -> None:
        config.set_dtype(config.dtype)
        super().__init__(config)
        if config.vlm_config is None or config.expert_config is None:
            raise ValueError("The configuration needs vlm_config and expert_config")
        backbone = config.vlm_config.text_config
        for field in ("model_type", "num_hidden_layers", "num_key_value_heads", "head_dim"):
            if getattr(backbone, field) != getattr(config.expert_config, field):
                raise ValueError(f"The expert must share the backbone's {field}")
        self.vlm = Cosmos3EdgeForConditionalGeneration._from_config(config.vlm_config)
        self.expert = ActionExpert(config)
        self.post_init()

    def get_input_embeddings(self) -> torch.nn.Module:
        return self.vlm.get_input_embeddings()

    @property
    def attention_kernel(self) -> str:
        """The attention implementation the model was loaded with."""
        kernel = self.config._attn_implementation or "sdpa"
        if kernel not in ATTENTION:
            raise ValueError(f"Unsupported attention implementation {kernel!r}")
        return kernel

    def _encode_observation(
        self, inputs: Mapping[str, torch.Tensor]
    ) -> tuple[PrefixCache, torch.Tensor]:
        """Run the backbone over the prompt.

        Returns:
            The backbone's keys and values, and for each row the rotary position that
            follows its last prompt token.
        """
        input_ids = inputs["input_ids"]
        valid = inputs["attention_mask"].bool()
        vlm = self.vlm.model
        text = vlm.language_model
        embeds = text.embed_tokens(input_ids)
        images = vlm.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"])
        images = torch.cat(images.pooler_output, dim=0).to(embeds.device, embeds.dtype)
        image_mask, _ = vlm.get_placeholder_mask(
            input_ids, inputs_embeds=embeds, image_features=images
        )
        embeds = embeds.masked_scatter(image_mask, images)
        # (3, B, L): temporal, height and width positions of every token.
        position_ids, _ = vlm.get_rope_index(
            input_ids,
            mm_token_type_ids=inputs["mm_token_type_ids"],
            image_grid_thw=inputs["image_grid_thw"],
            attention_mask=inputs["attention_mask"],
        )
        cos, sin = text.rotary_emb(embeds, position_ids)
        prefix = encode_prefix(
            text.layers,
            embeds[valid],
            cos[valid],
            sin[valid],
            _cumulative_lengths(valid),
            self.attention_kernel,
        )
        last = valid.shape[1] - 1 - valid.flip(1).long().argmax(dim=1)
        rows = torch.arange(valid.shape[0], device=valid.device)
        return prefix, position_ids[:, rows, last].max(dim=0).values + 1

    def _velocity(
        self,
        noisy_actions: torch.Tensor,
        flow_time: torch.Tensor,
        action_inputs: ActionInputs,
        prefix: PrefixCache,
        next_position: torch.Tensor,
    ) -> torch.Tensor:
        """Return the (B, H, 3) flow velocity of normalized waypoints at one flow time."""
        decoder = self.expert.expert
        embeds, in_use = self.expert.action_in_proj(noisy_actions, flow_time, action_inputs)
        horizon = noisy_actions.shape[1]
        # Measured poses take the positions right after the prompt and the waypoints follow;
        # an unmeasured pose slot takes none.
        poses = in_use[:, :-horizon]
        steps = torch.arange(horizon, device=in_use.device)
        offsets = torch.cat(
            [
                (poses.long().cumsum(dim=1) - 1).clamp_min(0),
                poses.sum(dim=1, keepdim=True) + steps,
            ],
            dim=1,
        )
        position_ids = (next_position[:, None] + offsets)[None].expand(3, -1, -1)
        cos, sin = decoder.rotary_emb(embeds, position_ids)
        cu_seqlens = _cumulative_lengths(in_use)
        hidden = decode_with_prefix(
            decoder.layers,
            embeds[in_use],
            cos[in_use],
            sin[in_use],
            cu_seqlens,
            prefix,
            self.attention_kernel,
        )
        hidden = decoder.norm(hidden)
        velocity = self.expert.action_out_proj(hidden[None]).reshape(-1, ACTION_DIM)
        # A row's waypoints are its last ``horizon`` tokens.
        waypoints = cu_seqlens[1:, None].long() - horizon + steps
        return velocity[waypoints].to(noisy_actions.dtype)

    @torch.inference_mode()
    def sample_actions(
        self,
        inputs: Mapping[str, torch.Tensor],
        action_inputs: ActionInputs,
        generator: torch.Generator | None = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Sample one waypoint sequence for each observation.

        Args:
            inputs: Processor output for B observations: ``input_ids``, ``attention_mask``,
                ``mm_token_type_ids``, ``pixel_values`` and ``image_grid_thw``, on the
                model's device.
            action_inputs: Embodiment, waypoint interval and pose history of each row.
            generator: Source of the initial noise, on the model's device.
            temperature: Scale of the initial noise.

        Returns:
            (B, H, 3) FP32 waypoints in the body frame at image time, in the units of
            ``ACTION_NAMES``.
        """
        config = self.config
        device = inputs["input_ids"].device
        batch = inputs["input_ids"].shape[0]
        action_inputs = action_inputs.to(device)
        action_inputs.validate(config)
        actions = temperature * torch.randn(
            (batch, config.action_horizon, ACTION_DIM), generator=generator, device=device
        )
        prefix, next_position = self._encode_observation(inputs)
        flow_times = torch.linspace(0.0, 1.0, config.num_inference_steps + 1, device=device)
        for step in range(config.num_inference_steps):
            flow_time = torch.full(
                (batch, 1, 1), flow_times[step], device=device, dtype=actions.dtype
            )
            velocity = self._velocity(actions, flow_time, action_inputs, prefix, next_position)
            actions = actions + (flow_times[step + 1] - flow_times[step]) * velocity
        return self.expert.denormalize(actions, action_inputs.embodiment_id)


AutoModel.register(Alpamayo2EdgeRoboticsConfig, Alpamayo2EdgeRobotics)
