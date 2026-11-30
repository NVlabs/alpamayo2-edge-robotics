# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the prompt the checkpoint was trained on for a question about camera images."""

import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2.functional import resize

from alpamayo2_edge_robotics.prompt import VISUAL_PLACEHOLDERS

MAX_IMAGES = 8
"""The most images one question shows."""
QUESTION_SYSTEM_PROMPT = "Analyze the visual input and respond accurately in the requested format."
# The area an image of a question is resized into.
_MIN_PIXELS = 163_840
_MAX_PIXELS = 196_608
# One visual token covers a 2 x 2 block of 16-pixel patches.
_PIXELS_PER_TOKEN_SIDE = 32
_MAX_ASPECT_RATIO = 200
# A reasoning block, or one that the token limit cut off before its closing tag.
_REASONING_BLOCK = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL)


def question_image_size(height: int, width: int) -> tuple[int, int]:
    """Return the (height, width) in pixels to which a question shows an image of this size.

    Both are multiples of 32, the side of one visual token, and the aspect ratio is kept as
    closely as that allows. The area is brought between 163,840 and 196,608 pixels, 160 to
    192 visual tokens, for an image up to seven times as long as wide; a more elongated one
    can end outside them. This is the rule of the checkpoint's image processor with those
    bounds.
    """
    if height < 1 or width < 1:
        raise ValueError("An image has at least one pixel each way")
    side = _PIXELS_PER_TOKEN_SIDE
    if height < side or width < side:
        scale = max(side / height, side / width)
        height, width = int(height * scale), int(width * scale)
    if max(height, width) / min(height, width) > _MAX_ASPECT_RATIO:
        raise ValueError(f"An image elongated more than {_MAX_ASPECT_RATIO} to 1 is not supported")
    resized_height = round(height / side) * side
    resized_width = round(width / side) * side
    if resized_height * resized_width > _MAX_PIXELS:
        shrink = math.sqrt(height * width / _MAX_PIXELS)
        resized_height = max(side, math.floor(height / shrink / side) * side)
        resized_width = max(side, math.floor(width / shrink / side) * side)
    elif resized_height * resized_width < _MIN_PIXELS:
        grow = math.sqrt(_MIN_PIXELS / (height * width))
        resized_height = math.ceil(height * grow / side) * side
        resized_width = math.ceil(width * grow / side) * side
    return resized_height, resized_width


def build_question_conversation(
    question: str,
    images: Sequence[np.ndarray],
    system_prompt: str | None = QUESTION_SYSTEM_PROMPT,
) -> list[dict[str, Any]]:
    """Build the chat messages for a question about front-camera images.

    Args:
        question: The question. Say in it which form the answer should take.
        images: One to eight uint8 RGB arrays of shape (H, W, 3). The prompt shows them in
            this order and labels them ``frame 0``, ``frame 1`` and so on, as in training.
            The checkpoint does not reliably tell several images apart by these labels.
        system_prompt: Text of the system message. None sends an empty system message: the
            checkpoint's chat template writes one when the conversation has none, so None
            and ``""`` give the same prompt.

    Returns:
        A system message, unless ``system_prompt`` is None, and a user message. Each image
        is a uint8 (3, h, w) tensor already resized to ``question_image_size``, the way the
        checkpoint's image processor resizes.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Give a question")
    for placeholder in VISUAL_PLACEHOLDERS:
        if placeholder in question or placeholder in (system_prompt or ""):
            raise ValueError(f"A question or system prompt cannot contain {placeholder}")
    if not 1 <= len(images) <= MAX_IMAGES:
        raise ValueError(f"Give a list of 1 to {MAX_IMAGES} images")
    content: list[dict[str, Any]] = [{"type": "text", "text": "Front camera: "}]
    for index, image in enumerate(images):
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise ValueError("Images must be uint8 RGB arrays of shape (H, W, 3)")
        resized = resize(
            torch.tensor(np.ascontiguousarray(image)).permute(2, 0, 1),
            list(question_image_size(*image.shape[:2])),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
        content.append({"type": "text", "text": f"frame {index} "})
        content.append({"type": "image", "image": resized.contiguous()})
    content.append({"type": "text", "text": question})
    messages = [{"role": "user", "content": content}]
    if system_prompt is not None:
        messages.insert(0, {"role": "system", "content": [{"type": "text", "text": system_prompt}]})
    return messages


def strip_reasoning(text: str) -> str:
    """Return generated text without reasoning and surrounding whitespace.

    Reasoning is every ``<think>`` block, closed or cut off, and whatever precedes a
    closing tag that is left without its opening one.
    """
    return _REASONING_BLOCK.sub("", text).rpartition("</think>")[2].strip()
