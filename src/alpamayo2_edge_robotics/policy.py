# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Predict waypoints from front-camera frames and a goal, and answer questions about frames."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike

from alpamayo2_edge_robotics.checkpoint import load_model, resolve_checkpoint
from alpamayo2_edge_robotics.models.expert import ActionInputs
from alpamayo2_edge_robotics.models.joint_attention import ATTENTION
from alpamayo2_edge_robotics.pose_history import build_pose_history
from alpamayo2_edge_robotics.processor import Alpamayo2EdgeRoboticsProcessor
from alpamayo2_edge_robotics.prompt import build_conversation
from alpamayo2_edge_robotics.question import (
    QUESTION_SYSTEM_PROMPT,
    build_question_conversation,
    strip_reasoning,
)


class PromptTooLongError(ValueError):
    """An observation needs more tokens than the checkpoint was trained on."""

    def __init__(self, sequence_length: int, limit: int) -> None:
        super().__init__(f"The prompt has {sequence_length} tokens; the limit is {limit}")
        self.sequence_length = sequence_length
        self.limit = limit


class WaypointPolicy:
    """Load a checkpoint, then pack observations and sample waypoints for its embodiments.

    Args:
        checkpoint: Local checkpoint directory. A Hugging Face repository id of the form
            ``owner/name`` is accepted too and downloaded at its latest commit, which is not
            pinned: download a fixed revision into a directory to load the same weights
            every time.
        device: Where the model runs. The default needs a CUDA GPU; ``"cpu"`` runs without
            one.
        dtype: Parameter dtype; BF16 on CUDA and FP32 elsewhere by default.
        attn_implementation: ``flash_attention_2`` or ``sdpa``; FlashAttention on CUDA and
            SDPA elsewhere by default. The two give slightly different waypoints.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        device: str | torch.device = "cuda",
        dtype: torch.dtype | None = None,
        attn_implementation: str | None = None,
    ) -> None:
        self.device = torch.device(device)
        on_cuda = self.device.type == "cuda"
        if attn_implementation is not None and attn_implementation not in ATTENTION:
            allowed = " or ".join(repr(name) for name in ATTENTION)
            raise ValueError(f"attn_implementation must be {allowed}, not {attn_implementation!r}")
        if on_cuda and not torch.cuda.is_available():
            raise RuntimeError(
                f'PyTorch finds no CUDA device for device="{self.device}"; pass device="cpu" '
                "to run on the CPU, which is slower (FP32, PyTorch attention)"
            )
        self.checkpoint = resolve_checkpoint(checkpoint)
        self.model = load_model(
            self.checkpoint,
            device=self.device,
            dtype=dtype or (torch.bfloat16 if on_cuda else torch.float32),
            attn_implementation=attn_implementation or ("flash_attention_2" if on_cuda else "sdpa"),
        )
        self.config = self.model.config
        self.processor = Alpamayo2EdgeRoboticsProcessor(self.checkpoint)
        self._generator = torch.Generator(device=self.device)
        self._generator.seed()

    def pack(
        self,
        goal: str,
        frames: Sequence[np.ndarray],
        frame_indices: Sequence[int],
        embodiment: str | None = None,
        image_time_s: float | None = None,
        world_odometry: ArrayLike | None = None,
    ) -> dict[str, Any]:
        """Build the model inputs of one observation.

        Args:
            goal: The instruction, or ``prompt.point_goal`` of a goal position.
            frames: Front-camera frames as uint8 RGB arrays of shape (H, W, 3), oldest first
                and ending with the current one.
            frame_indices: Index of each frame in its episode:
                ``prompt.history_frame_indices`` of the current index.
            embodiment: One of the checkpoint's embodiment names; optional if it has one.
            image_time_s: Time of the current frame on the odometry clock. Needed, with
                ``world_odometry``, by an embodiment whose waypoints are spaced in time.
            world_odometry: Rows of [time_s, x_m, y_m] followed by a world yaw in radians or
                a body-to-world xyzw quaternion, covering the seconds before the frame. The
                newest row cannot be older than the frame: nothing is extrapolated.

        Returns:
            ``inputs`` for the backbone and ``action_inputs`` for the expert, both on the
            CPU.
        """
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("Give a goal")
        config = self.config
        embodiment_id = config.embodiment_id(embodiment)
        interval = config.action_interval_s[embodiment_id]
        horizon = config.pose_history_horizon
        history = {
            "pose_history": np.zeros((horizon, 3), dtype=np.float32),
            "pose_history_mask": np.zeros((horizon, 3), dtype=bool),
            "pose_history_time_s": np.zeros(horizon, dtype=np.float32),
            "pose_history_time_mask": np.zeros(horizon, dtype=bool),
        }
        if interval > 0 and horizon:
            if image_time_s is None or world_odometry is None:
                raise ValueError(
                    f"Embodiment {config.embodiment_names[embodiment_id]!r} needs image_time_s "
                    "and world_odometry"
                )
            history = build_pose_history(
                image_time_s=image_time_s,
                world_odometry=world_odometry,
                horizon=horizon,
                interval_s=interval,
            )
        elif world_odometry is not None:
            raise ValueError("This embodiment does not use odometry")
        inputs = self.processor([build_conversation(goal, frames, frame_indices)])
        length = int(inputs["attention_mask"].sum())
        if length > config.model_max_length:
            raise PromptTooLongError(length, config.model_max_length)
        action_inputs = ActionInputs(
            embodiment_id=torch.tensor([embodiment_id]),
            action_interval_s=torch.tensor([interval], dtype=torch.float32),
            **{name: torch.from_numpy(value)[None] for name, value in history.items()},
        )
        return {"inputs": inputs, "action_inputs": action_inputs}

    def sample(
        self,
        batch: dict[str, Any],
        seed: int | None = None,
        generator: torch.Generator | None = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Sample (B, H, 3) FP32 waypoints on the CPU for a packed batch.

        A seed reproduces one draw. A generator, which must be on the policy's device,
        advances between calls. With neither, a generator owned by the policy advances.
        """
        if seed is not None and generator is not None:
            raise ValueError("Give a seed or a generator, not both")
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        inputs = {name: value.to(self.device) for name, value in batch["inputs"].items()}
        actions = self.model.sample_actions(
            inputs,
            batch["action_inputs"],
            generator=self._generator if generator is None else generator,
            temperature=temperature,
        )
        return actions.to("cpu", torch.float32)

    def predict(
        self,
        goal: str,
        frames: Sequence[np.ndarray],
        frame_indices: Sequence[int],
        embodiment: str | None = None,
        image_time_s: float | None = None,
        world_odometry: ArrayLike | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """Return (H, 3) waypoints for one observation; see ``pack`` for the arguments.

        Each waypoint is [forward_m, left_m, yaw_rad] in the body frame at the current
        frame: x forward, y left, yaw positive to the left.
        """
        batch = self.pack(
            goal=goal,
            frames=frames,
            frame_indices=frame_indices,
            embodiment=embodiment,
            image_time_s=image_time_s,
            world_odometry=world_odometry,
        )
        actions = self.sample(batch, seed=seed)[0]
        if not torch.isfinite(actions).all():
            raise ValueError("The model returned nonfinite waypoints")
        return actions.numpy()

    def answer(
        self,
        question: str,
        images: Sequence[np.ndarray],
        system_prompt: str | None = QUESTION_SYSTEM_PROMPT,
        max_new_tokens: int = 128,
    ) -> str:
        """Answer a question about front-camera images in text.

        Ask short questions about one image and say in them which form the answer takes,
        such as "Answer yes or no". With several images the checkpoint does not reliably
        tell them apart: a question about one of them, such as "frame 1", is often answered
        about another one. The backbone decodes greedily; the action expert is not used.

        Args:
            question: The question.
            images: One to eight uint8 RGB arrays of shape (H, W, 3). The prompt shows them
                in this order and labels them ``frame 0``, ``frame 1`` and so on.
            system_prompt: Text of the system message. None sends an empty system message.
            max_new_tokens: Generation stops after this many tokens. The limit counts every
                generated token, including reasoning the answer does not show, so the answer
                can be shorter than the limit, or empty.

        Returns:
            The answer without reasoning blocks and special tokens.
        """
        conversation = build_question_conversation(question, images, system_prompt)
        inputs = self.processor([conversation], keep_empty_reasoning=True)
        length = inputs["input_ids"].shape[1]
        if length > self.config.model_max_length:
            raise PromptTooLongError(length, self.config.model_max_length)
        tokenizer = self.processor.tokenizer
        tokens = self.model.vlm.generate(
            **{name: value.to(self.device) for name, value in inputs.items()},
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        return strip_reasoning(tokenizer.decode(tokens[0, length:], skip_special_tokens=True))
