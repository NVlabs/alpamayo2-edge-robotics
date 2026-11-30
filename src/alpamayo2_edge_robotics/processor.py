# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Turn chat messages with images into the backbone's token and patch tensors."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoProcessor

# The checkpoint's chat template ends a generation prompt with an empty reasoning block.
# The model was trained to predict waypoints right after the assistant header, and to write
# the answer to a question after the block.
_EMPTY_REASONING = "<think></think>"


class Alpamayo2EdgeRoboticsProcessor:
    """Render, tokenize and patchify the conversations that ``prompt`` and ``question`` build.

    Images are used at the size they have in the messages.
    """

    def __init__(self, checkpoint: str | Path) -> None:
        self.processor = AutoProcessor.from_pretrained(str(checkpoint))
        self.tokenizer = self.processor.tokenizer
        if self.tokenizer.pad_token_id is None:
            raise ValueError("The checkpoint's tokenizer has no padding token")
        image_processor = self.processor.image_processor
        # Patches leave the image processor as uint8, flattened pixel by pixel with a pixel's
        # channels adjacent. They are normalized here, with the rescaling to [0, 1] folded
        # into the statistics.
        scale = 1.0 / image_processor.rescale_factor
        self._mean = torch.tensor(image_processor.image_mean, dtype=torch.float32) * scale
        self._std = torch.tensor(image_processor.image_std, dtype=torch.float32) * scale
        self._values_per_channel = image_processor.temporal_patch_size

    def _encode(
        self, messages: Sequence[dict[str, Any]], keep_empty_reasoning: bool
    ) -> dict[str, torch.Tensor]:
        images = [
            entry["image"]
            for message in messages
            for entry in message["content"]
            if entry.get("type") == "image"
        ]
        if not images:
            raise ValueError("The conversation has no image")
        for image in images:
            if image.dtype != torch.uint8 or image.dim() != 3 or image.shape[0] != 3:
                raise ValueError("Images must be uint8 tensors of shape (3, H, W)")
        if len({tuple(image.shape) for image in images}) == 1:
            images = torch.stack(images)
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            add_vision_id=False,
            enable_thinking=False,
        )
        if not keep_empty_reasoning:
            text = text.removesuffix(_EMPTY_REASONING)
        encoded = self.processor(
            text=text,
            images=images,
            padding=False,
            return_tensors="pt",
            return_mm_token_type_ids=True,
            do_resize=False,
            do_rescale=False,
            do_normalize=False,
        )
        return {
            "input_ids": encoded["input_ids"][0],
            "attention_mask": encoded["attention_mask"][0],
            "mm_token_type_ids": encoded["mm_token_type_ids"][0],
            "pixel_values": encoded["pixel_values"],
            "image_grid_thw": encoded["image_grid_thw"],
        }

    def __call__(
        self,
        conversations: Sequence[Sequence[dict[str, Any]]],
        keep_empty_reasoning: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Encode a batch of conversations.

        Args:
            conversations: The messages of each prompt.
            keep_empty_reasoning: End every prompt with the template's empty reasoning
                block, after which the model writes an answer in text. A prompt for
                waypoints ends before it.

        Returns:
            ``input_ids``, ``attention_mask`` and ``mm_token_type_ids`` of shape (B, L),
            padded on the left; ``pixel_values`` (patches, values) FP32 normalized patches of
            every image in the batch; ``image_grid_thw`` (images, 3) patch grid of each image.
        """
        if not conversations:
            raise ValueError("Give at least one conversation")
        rows = [self._encode(messages, keep_empty_reasoning) for messages in conversations]
        padding = {"input_ids": self.tokenizer.pad_token_id, "attention_mask": 0}
        batch = {
            name: pad_sequence(
                [row[name] for row in rows],
                batch_first=True,
                padding_value=padding.get(name, 0),
                padding_side="left",
            )
            for name in ("input_ids", "attention_mask", "mm_token_type_ids")
        }
        patches = torch.cat([row["pixel_values"] for row in rows])
        if patches.dtype != torch.uint8 or patches.dim() != 2:
            raise ValueError("The image processor must return uint8 (patches, values) tensors")
        channels = patches.to(torch.float32).view(-1, self._mean.numel(), self._values_per_channel)
        channels = (channels - self._mean[None, :, None]) / self._std[None, :, None]
        batch["pixel_values"] = channels.view(patches.shape)
        batch["image_grid_thw"] = torch.cat([row["image_grid_thw"] for row in rows])
        return batch
