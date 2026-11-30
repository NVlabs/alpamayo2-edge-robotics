# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tiny randomly initialized model and batch for CPU tests."""

import pytest
import torch
from transformers import AutoConfig

from alpamayo2_edge_robotics.config import Alpamayo2EdgeRoboticsConfig
from alpamayo2_edge_robotics.models.alpamayo2_edge_robotics import Alpamayo2EdgeRobotics
from alpamayo2_edge_robotics.models.expert import ActionInputs

POSE_HISTORY_HORIZON = 4
IMAGE_TOKEN = 3


def tiny_vlm_config() -> dict:
    """Return a two-layer Cosmos3-Edge configuration as a dictionary."""
    text = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "head_dim": 16,
        "vocab_size": 512,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000,
            "mrope_section": [4, 2, 2],
        },
    }
    vision = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "patch_size": 2,
        "temporal_patch_size": 1,
        "spatial_merge_size": 2,
        "num_patches": 4,
    }
    config = AutoConfig.for_model(
        "cosmos3_edge",
        text_config=text,
        vision_config=vision,
        projector_hidden_size=64,
        image_token_id=IMAGE_TOKEN,
        vision_start_token_id=4,
        vision_end_token_id=5,
        video_token_id=6,
        tie_word_embeddings=False,
    )
    return config.to_dict()


@pytest.fixture
def config() -> Alpamayo2EdgeRoboticsConfig:
    vlm = tiny_vlm_config()
    return Alpamayo2EdgeRoboticsConfig(
        vlm_config=vlm,
        expert_config={**vlm["text_config"], "hidden_size": 32, "intermediate_size": 64},
        embodiment_names=["indoor", "offroad"],
        action_interval_s=[0.0, 0.5],
        action_mean=[[0.5, 0.0, 0.0], [8.0, 0.1, 0.0]],
        action_std=[[0.4, 0.2, 0.5], [7.0, 2.0, 0.3]],
        action_horizon=4,
        pose_history_horizon=POSE_HISTORY_HORIZON,
        num_inference_steps=3,
        dtype="float32",
    )


@pytest.fixture
def model(config) -> Alpamayo2EdgeRobotics:
    torch.manual_seed(0)
    return Alpamayo2EdgeRobotics(config).eval()


@pytest.fixture
def inputs() -> dict[str, torch.Tensor]:
    """Two left-padded prompts of different lengths, each with one 2 x 2 patch image."""
    ids = torch.tensor([[0, 0, 4, 3, 5, 40, 7, 210, 211, 2], [0, 4, 3, 5, 41, 42, 7, 212, 213, 2]])
    return {
        "input_ids": ids,
        "attention_mask": ids.ne(0).long(),
        "mm_token_type_ids": ids.eq(IMAGE_TOKEN).int(),
        "pixel_values": torch.randn(8, 12, generator=torch.Generator().manual_seed(1)),
        "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2]]),
    }


def action_inputs(embodiment_ids: list[int], intervals: list[float]) -> ActionInputs:
    """Return conditioning without measured pose history."""
    batch = len(embodiment_ids)
    return ActionInputs(
        embodiment_id=torch.tensor(embodiment_ids),
        action_interval_s=torch.tensor(intervals, dtype=torch.float32),
        pose_history=torch.zeros(batch, POSE_HISTORY_HORIZON, 3),
        pose_history_mask=torch.zeros(batch, POSE_HISTORY_HORIZON, 3, dtype=torch.bool),
        pose_history_time_s=torch.zeros(batch, POSE_HISTORY_HORIZON),
        pose_history_time_mask=torch.zeros(batch, POSE_HISTORY_HORIZON, dtype=torch.bool),
    )


def row(inputs: dict[str, torch.Tensor], index: int) -> dict[str, torch.Tensor]:
    """Return one prompt of the batch without its padding."""
    keep = inputs["attention_mask"][index].bool()
    return {
        "input_ids": inputs["input_ids"][index, keep][None],
        "attention_mask": inputs["attention_mask"][index, keep][None],
        "mm_token_type_ids": inputs["mm_token_type_ids"][index, keep][None],
        "pixel_values": inputs["pixel_values"][4 * index : 4 * index + 4],
        "image_grid_thw": inputs["image_grid_thw"][index : index + 1],
    }
