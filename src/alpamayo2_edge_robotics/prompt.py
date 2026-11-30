# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the prompt the checkpoint was trained on from front-camera frames and a goal."""

import json
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from PIL import Image

HISTORY_FRAMES = 8
"""Frames in a prompt, the current one included."""
OFFROAD_FRAME_SPACING_M = 0.25
"""The ``offroad`` embodiment expects frames this far apart along the driven path. A camera
frame is kept once the path since the last kept frame, summed from frame to frame on the
ground plane, has reached this length. Its frame indices count kept frames."""
OFFROAD_CLIP_FRAMES = 120
"""The ``offroad`` embodiment expects the index of a kept frame to restart at 0 after this
many kept frames, so indices run from 0 to 119. It also restarts after an interruption of the
drive, such as a gap of more than one second in the odometry, a camera timestamp that repeats
or a jump of the odometry position. A prompt shows kept frames since the last restart only."""
OFFROAD_GOAL_FRAMES_AHEAD = 16
"""The ``offroad`` embodiment expects as its goal the position the vehicle is to reach this
many kept frames after the current one."""
SYSTEM_PROMPT = "You are a multimodal assistant for embodied navigation and visual understanding."
_INTRODUCTION = (
    "You are given a short history of multi-view egocentric observations, "
    "then a navigation instruction."
)
_TASK = "Predict the trajectory that follows the instruction."
# Training shared this many visual tokens between four views of every frame, with the bounds
# below for one image. The front view keeps the share it had there.
_TOKEN_BUDGET = 4096
_MIN_IMAGE_TOKENS = 64
_MAX_IMAGE_TOKENS = 256
_VIEW_WEIGHTS = np.array([1.0, 2.0, 1.0, 0.5])  # left, front, right, back
_FRONT = 1
# One visual token covers a 2 x 2 block of 16-pixel patches.
_PIXELS_PER_TOKEN_SIDE = 32
VISUAL_PLACEHOLDERS = ("<|image_pad|>", "<|video_pad|>")
"""The processor puts the patches of an image or a video where a prompt has one of these, so
the text a caller gives cannot contain them."""


def history_frame_indices(current_index: int) -> list[int]:
    """Return the episode frames a prompt shows when the latest frame has this index.

    The latest frame comes last. Up to seven earlier ones are spread evenly between the first
    frame of the episode and the frame before the latest.
    """
    if current_index < 0:
        raise ValueError("Frame indices start at zero")
    earlier = min(current_index, HISTORY_FRAMES - 1)
    if not earlier:
        return [current_index]
    spread = np.linspace(0, current_index - 1, earlier, dtype=np.int32)
    return np.unique(spread).tolist() + [current_index]


def front_image_tokens(frame_count: int) -> list[int]:
    """Return the visual token budget of each frame's front image, oldest frame first."""
    if not 1 <= frame_count <= HISTORY_FRAMES:
        raise ValueError(f"A prompt shows 1 to {HISTORY_FRAMES} frames")
    views = len(_VIEW_WEIGHTS)
    cells = frame_count * views
    budget = max(cells * _MIN_IMAGE_TOKENS, min(cells * _MAX_IMAGE_TOKENS, _TOKEN_BUDGET))
    allocation = np.full((frame_count, views), _MIN_IMAGE_TOKENS, dtype=np.int64)
    remaining = budget - cells * _MIN_IMAGE_TOKENS
    # Later frames weigh more, up to e**3 for the latest.
    recency = (
        np.exp(3.0 * np.arange(frame_count, dtype=np.float64) / (frame_count - 1))
        if frame_count > 1
        else np.ones(1)
    )
    weights = np.outer(recency, _VIEW_WEIGHTS)
    open_cells = np.ones_like(allocation, dtype=bool)
    while remaining > 0 and open_cells.any():
        open_weights = weights * open_cells
        share = open_weights / open_weights.sum() * remaining
        increment = np.minimum(np.floor(share).astype(np.int64), _MAX_IMAGE_TOKENS - allocation)
        if increment.sum() <= 0:
            # Less than one token per cell is left: the heaviest cells take it.
            for cell in open_weights.flatten().argsort()[::-1]:
                frame, view = divmod(int(cell), views)
                take = min(int(remaining), _MAX_IMAGE_TOKENS - int(allocation[frame, view]))
                allocation[frame, view] += take
                remaining -= take
                if remaining <= 0:
                    break
            break
        allocation += increment
        remaining -= int(increment.sum())
        open_cells = allocation < _MAX_IMAGE_TOKENS
    return allocation[:, _FRONT].tolist()


def _resize_to_tokens(frame: np.ndarray, tokens: int) -> torch.Tensor:
    """Resize an (H, W, 3) frame to about ``tokens`` visual tokens, keeping its aspect ratio."""
    image = Image.fromarray(frame).convert("RGB")
    aspect = image.height / image.width
    height = max(1, int(math.sqrt(tokens * aspect))) * _PIXELS_PER_TOKEN_SIDE
    width = max(1, int(math.sqrt(tokens / aspect))) * _PIXELS_PER_TOKEN_SIDE
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).contiguous()


def format_goal(goal: str) -> str:
    """Return the goal with its closing punctuation replaced by one period."""
    text = goal.rstrip()
    while text.endswith((".", "!", "?", "。", "！", "？")):
        text = text[:-1].rstrip()
    if not text:
        raise ValueError("The goal is empty")
    return text + "."


def point_goal(forward_m: float, left_m: float) -> str:
    """Phrase a goal point in the current body frame as the ``offroad`` embodiment expects.

    The embodiment expects the position ``OFFROAD_GOAL_FRAMES_AHEAD`` kept frames ahead: a point
    a short way ahead on the path, which the predicted waypoints usually pass.
    """
    if not all(math.isfinite(value) for value in (forward_m, left_m)):
        raise ValueError("The goal position must be finite")
    return (
        f"Navigate toward the point {forward_m:.6f} m forward "
        f"and {left_m:.6f} m left in the current GPS reference frame."
    )


def _frame_index(value: Any) -> int:
    """Return a frame index as an ``int``, refusing a fraction or text instead of converting it."""
    try:
        index = int(value)
    except (TypeError, ValueError, OverflowError):
        index = None
    if index is None or index != value:
        raise ValueError(f"Frame indices must be integers, not {value!r}")
    return index


def build_conversation(
    goal: str, frames: Sequence[np.ndarray], frame_indices: Sequence[int]
) -> list[dict[str, Any]]:
    """Build the chat messages for one observation.

    Args:
        goal: The instruction, or the output of ``point_goal``.
        frames: Front-camera frames as uint8 RGB arrays of shape (H, W, 3), oldest first
            and ending with the current one.
        frame_indices: Index of each frame in its episode: ``history_frame_indices`` of
            the current index.

    Returns:
        A system and a user message. Each image is a uint8 (3, h, w) tensor already resized
        to its token budget.
    """
    indices = [_frame_index(index) for index in frame_indices]
    if len(frames) != len(indices) or not indices:
        raise ValueError("Give one frame index per frame")
    if indices != history_frame_indices(indices[-1]):
        raise ValueError(
            f"Frames {indices} are not the history of frame {indices[-1]}: "
            f"{history_frame_indices(indices[-1])}"
        )
    content = []
    text = f"{_INTRODUCTION}\n\nObservations:"
    for frame, index, tokens in zip(frames, indices, front_image_tokens(len(indices))):
        frame = np.asarray(frame)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
            raise ValueError("Frames must be uint8 RGB arrays of shape (H, W, 3)")
        content.append({"type": "text", "text": f"{text}\nTime step {index} Front View "})
        content.append({"type": "image", "image": _resize_to_tokens(frame, tokens)})
        text = ""
    for placeholder in VISUAL_PLACEHOLDERS:
        if placeholder in goal:
            raise ValueError(f"A goal cannot contain {placeholder}")
    instruction = json.dumps({"goal": format_goal(goal)}, ensure_ascii=False, separators=(",", ":"))
    content.append(
        {"type": "text", "text": f"\n\nNavigation instruction: {instruction}\n\n{_TASK}"}
    )
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]
