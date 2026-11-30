# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end checks on a released checkpoint, named by ALPAMAYO2_EDGE_ROBOTICS_CHECKPOINT."""

import os

import numpy as np
import pytest
import torch

from alpamayo2_edge_robotics.policy import PromptTooLongError, WaypointPolicy
from alpamayo2_edge_robotics.prompt import front_image_tokens, history_frame_indices, point_goal

CHECKPOINT = os.environ.get("ALPAMAYO2_EDGE_ROBOTICS_CHECKPOINT")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not CHECKPOINT or not torch.cuda.is_available(),
        reason="needs a GPU and ALPAMAYO2_EDGE_ROBOTICS_CHECKPOINT",
    ),
]


@pytest.fixture(scope="module")
def policy():
    return WaypointPolicy(CHECKPOINT, attn_implementation="sdpa")


def frames(count, height=720, width=720):
    rng = np.random.default_rng(0)
    return [rng.integers(0, 255, (height, width, 3), dtype=np.uint8) for _ in range(count)]


def test_indoor_waypoints_are_reproducible_with_a_seed(policy):
    indices = history_frame_indices(12)
    observation = {"goal": "Walk to the door.", "frames": frames(8), "frame_indices": indices}
    waypoints = policy.predict(embodiment="indoor", seed=3, **observation)
    assert waypoints.shape == (policy.config.action_horizon, 3) and np.isfinite(waypoints).all()
    assert np.array_equal(waypoints, policy.predict(embodiment="indoor", seed=3, **observation))
    assert not np.array_equal(waypoints, policy.predict(embodiment="indoor", seed=4, **observation))


def test_prompt_length_follows_the_image_token_budgets(policy):
    batch = policy.pack("Stop.", frames(8), history_frame_indices(30), embodiment="indoor")
    inputs = batch["inputs"]
    image_tokens = int((inputs["input_ids"] == policy.config.vlm_config.image_token_id).sum())
    # A square frame takes the largest square grid of tokens within its budget.
    assert image_tokens == sum(int(tokens**0.5) ** 2 for tokens in front_image_tokens(8))
    assert inputs["pixel_values"].dtype == torch.float32
    assert inputs["pixel_values"].abs().max() <= 1.0


def test_offroad_needs_odometry_and_indoor_refuses_it(policy):
    times = 50.0 + np.arange(60) / 10
    odometry = np.stack([times, 3.0 * (times - 50.0), np.zeros(60), np.zeros(60)], axis=1)
    observation = {
        "goal": point_goal(10.0, 2.0),
        "frames": frames(1, height=540, width=960),
        "frame_indices": [0],
    }
    with pytest.raises(ValueError, match="world_odometry"):
        policy.predict(embodiment="offroad", **observation)
    with pytest.raises(ValueError, match="odometry"):
        policy.predict(embodiment="indoor", world_odometry=odometry, **observation)
    waypoints = policy.predict(
        embodiment="offroad", image_time_s=55.0, world_odometry=odometry, seed=0, **observation
    )
    assert waypoints.shape == (policy.config.action_horizon, 3) and np.isfinite(waypoints).all()


def test_an_overlong_prompt_is_refused(policy):
    with pytest.raises(PromptTooLongError):
        policy.pack("door " * 9000, frames(1), [0], embodiment="indoor")
