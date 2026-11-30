# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from alpamayo2_edge_robotics.prompt import (
    build_conversation,
    format_goal,
    front_image_tokens,
    history_frame_indices,
    point_goal,
)


@pytest.mark.parametrize(
    "current,indices",
    [
        (0, [0]),
        (3, [0, 1, 2, 3]),
        (7, [0, 1, 2, 3, 4, 5, 6, 7]),
        (8, [0, 1, 2, 3, 4, 5, 7, 8]),
        (25, [0, 4, 8, 12, 16, 20, 24, 25]),
    ],
)
def test_history_spreads_over_the_episode_and_ends_at_the_current_frame(current, indices):
    assert history_frame_indices(current) == indices


def test_recent_frames_get_the_larger_token_budgets():
    assert front_image_tokens(1) == [256]
    assert front_image_tokens(4) == [256] * 4
    assert front_image_tokens(8) == [81, 91, 106, 129, 164, 220, 256, 256]
    with pytest.raises(ValueError):
        front_image_tokens(9)


def test_conversation_interleaves_frame_labels_and_resized_images():
    frames = [np.full((720, 720, 3), shade, dtype=np.uint8) for shade in (10, 20, 30)]
    system, user = build_conversation("Go to the kitchen", frames, [0, 1, 2])
    assert system["role"] == "system" and user["role"] == "user"
    texts = [entry["text"] for entry in user["content"] if entry["type"] == "text"]
    images = [entry["image"] for entry in user["content"] if entry["type"] == "image"]
    assert [entry["type"] for entry in user["content"]] == ["text", "image"] * 3 + ["text"]
    assert texts[0].endswith("Observations:\nTime step 0 Front View ")
    assert texts[1:3] == ["\nTime step 1 Front View ", "\nTime step 2 Front View "]
    assert texts[3] == (
        '\n\nNavigation instruction: {"goal":"Go to the kitchen."}'
        "\n\nPredict the trajectory that follows the instruction."
    )
    # 256 tokens of a square image are 16 x 16 cells of 32 pixels.
    assert [tuple(image.shape) for image in images] == [(3, 512, 512)] * 3
    assert [int(image[0, 0, 0]) for image in images] == [10, 20, 30]


def test_wide_frames_keep_their_aspect_ratio():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    _, user = build_conversation("Stop", [frame], [0])
    assert tuple(user["content"][1]["image"].shape) == (3, 384, 672)


def test_frames_that_are_not_the_history_of_the_current_frame_are_refused():
    frames = [np.zeros((64, 64, 3), dtype=np.uint8)] * 2
    with pytest.raises(ValueError, match="history"):
        build_conversation("Stop", frames, [3, 9])
    with pytest.raises(ValueError, match="uint8"):
        build_conversation("Stop", [np.zeros((64, 64, 3), dtype=np.float32)], [0])


@pytest.mark.parametrize(
    "goal,formatted",
    [
        ("Walk to the door", "Walk to the door."),
        ("Walk to the door!?  ", "Walk to the door."),
        ("走到门口。", "走到门口."),
    ],
)
def test_goal_ends_with_one_period(goal, formatted):
    assert format_goal(goal) == formatted


def test_point_goal_states_the_position_in_metres():
    assert point_goal(7.25, -1.5) == (
        "Navigate toward the point 7.250000 m forward and -1.500000 m left "
        "in the current GPS reference frame."
    )
    with pytest.raises(ValueError):
        point_goal(float("nan"), 0.0)
