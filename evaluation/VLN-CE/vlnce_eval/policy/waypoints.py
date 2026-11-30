# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Waypoint requests and responses; numpy and the standard library suffice on Habitat."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from vlnce_eval.policy import wire as framing
from vlnce_eval.policy.client import PolicyClient, PolicyClientError
from vlnce_eval.policy.history import history_indices

PROTOCOL_VERSION = framing.PROTOCOL_VERSION
CONTENT_TYPE = "application/x-vlnce-waypoints"
ACTION_DIM = 3
DEFAULT_HORIZON = 8
DEFAULT_FRAME_HW = (720, 720)
MAX_HISTORY_FRAMES = 8
MAX_FRAME_SIDE = 4096
MODEL_MAX_LENGTH = 8192


def contract_info(horizon: int = DEFAULT_HORIZON) -> dict[str, Any]:
    """Describe the observations of a request and the waypoints of a response."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise framing.WireError("horizon must be a positive integer")
    return {
        "action_dim": ACTION_DIM,
        "horizon": horizon,
        "state_dim": 0,
        "action_dt": 0.0,
        "action_dt_mask": False,
        "max_history": MAX_HISTORY_FRAMES,
        "history": "evenly_spread_episode_steps",
        "frame_hw": list(DEFAULT_FRAME_HW),
        "camera": {"view": "front", "hfov_deg": 120, "height_m": 0.88, "pitch_deg": 0},
        "prompt": "instruction_only",
        "model_max_length": MODEL_MAX_LENGTH,
        "chunk_layout": "current_body_cumulative_x_forward_m_y_left_m_yaw_left_rad",
    }


@dataclass(frozen=True)
class InferRequest:
    """The history frames, their step indices in the episode and the unchanged instruction."""

    frames: np.ndarray
    frame_indices: list[int]
    instruction: str
    episode_id: str
    request_index: int


@dataclass(frozen=True)
class InferResponse:
    """Positive-N denormalized cumulative poses, seed and server timings."""

    chunk: np.ndarray
    seed: int
    episode_id: str
    request_index: int
    timings: dict[str, float]
    sequence_length: int


def validate_request(request: InferRequest) -> InferRequest:
    """Reject padded/timed history and malformed images before inference."""
    indices = request.frame_indices
    if (
        not isinstance(indices, list)
        or not indices
        or any(type(index) is not int or index < 0 for index in indices)
        or indices != history_indices(indices[-1])
    ):
        raise framing.WireError(
            "frame_indices must be the evenly spread history ending at the current step"
        )
    frames = np.asarray(request.frames)
    if (
        frames.dtype != np.uint8
        or frames.ndim != 4
        or frames.shape[0] != len(indices)
        or frames.shape[3] != 3
        or not 0 < min(frames.shape[1:3]) <= max(frames.shape[1:3]) <= MAX_FRAME_SIDE
    ):
        raise framing.WireError("frames must be uint8 [history, height, width, 3] RGB")
    framing.validate_instruction(request.instruction)
    framing.validate_episode_id(request.episode_id)
    framing.validate_request_index(request.request_index)
    return replace(request, frames=np.ascontiguousarray(frames))


def validate_chunk(chunk: np.ndarray, horizon: int | None = None) -> np.ndarray:
    """Accept finite positive-N cumulative poses; optionally enforce an advertised horizon."""
    chunk = np.asarray(chunk)
    if (
        chunk.ndim != 2
        or chunk.shape[0] < 1
        or chunk.shape[1] != ACTION_DIM
        or chunk.dtype != np.float32
        or not np.isfinite(chunk).all()
    ):
        raise framing.WireError("chunk must be finite float32 shape (N, 3), N > 0")
    if horizon is not None and chunk.shape[0] != contract_info(horizon)["horizon"]:
        raise framing.WireError("chunk horizon differs from the server contract")
    return np.ascontiguousarray(chunk, dtype="<f4")


def _validate_timings(timings: Any) -> dict[str, float]:
    if not isinstance(timings, dict) or any(
        key not in timings for key in ("pack_s", "sample_s", "infer_s")
    ):
        raise framing.WireError("timings must contain pack_s, sample_s and infer_s")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        for value in timings.values()
    ):
        raise framing.WireError("timings must be finite nonnegative numbers")
    return timings


def _validate_sequence_length(length: Any) -> int:
    if (
        isinstance(length, bool)
        or not isinstance(length, int)
        or not 0 < length <= MODEL_MAX_LENGTH
    ):
        raise framing.WireError("sequence_length must lie in [1, 8192]")
    return length


def _decode_array(spec: dict, payload: bytes, expected_dtype: str) -> np.ndarray:
    if not isinstance(spec, dict) or spec.get("dtype") != expected_dtype:
        raise framing.WireError("incorrect array dtype descriptor")
    shape = spec.get("shape")
    if not isinstance(shape, list) or not shape or any(type(x) is not int or x < 1 for x in shape):
        raise framing.WireError("array shape must contain positive integers")
    if math.prod(shape) * np.dtype(expected_dtype).itemsize != len(payload):
        raise framing.WireError("array descriptor does not match payload size")
    return np.frombuffer(payload, dtype=expected_dtype).reshape(shape).copy()


def encode_request(request: InferRequest) -> bytes:
    request = validate_request(request)
    header = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol": CONTENT_TYPE,
        "frame_indices": request.frame_indices,
        "instruction": request.instruction,
        "episode_id": request.episode_id,
        "request_index": request.request_index,
        "frames": {"dtype": "|u1", "shape": list(request.frames.shape)},
    }
    return framing.encode_frame(header, request.frames.tobytes())


def decode_request(body: bytes) -> InferRequest:
    header, payload = framing.decode_frame(body)
    if header.get("protocol") != CONTENT_TYPE:
        raise framing.WireError("incorrect waypoint protocol")
    if "seed" in header:
        raise framing.WireError("request seed overrides are not allowed")
    required = ("frames", "frame_indices", "instruction", "episode_id", "request_index")
    if any(key not in header for key in required):
        raise framing.WireError("request lacks a required field")
    return validate_request(
        InferRequest(
            _decode_array(header["frames"], payload, "|u1"),
            header["frame_indices"],
            header["instruction"],
            header["episode_id"],
            header["request_index"],
        )
    )


def encode_response(response: InferResponse) -> bytes:
    chunk = validate_chunk(response.chunk)
    header = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol": CONTENT_TYPE,
        "chunk": {"dtype": "<f4", "shape": list(chunk.shape)},
        "seed": framing.validate_seed(response.seed),
        "episode_id": framing.validate_episode_id(response.episode_id),
        "request_index": framing.validate_request_index(response.request_index),
        "timings": _validate_timings(response.timings),
        "sequence_length": _validate_sequence_length(response.sequence_length),
    }
    return framing.encode_frame(header, chunk.tobytes())


def decode_response(body: bytes) -> InferResponse:
    header, payload = framing.decode_frame(body)
    if header.get("protocol") != CONTENT_TYPE:
        raise framing.WireError("incorrect waypoint protocol")
    required = ("chunk", "seed", "episode_id", "request_index", "timings", "sequence_length")
    if any(key not in header for key in required):
        raise framing.WireError("response lacks a required field")
    return InferResponse(
        validate_chunk(_decode_array(header["chunk"], payload, "<f4")),
        framing.validate_seed(header["seed"]),
        framing.validate_episode_id(header["episode_id"]),
        framing.validate_request_index(header["request_index"]),
        _validate_timings(header["timings"]),
        _validate_sequence_length(header["sequence_length"]),
    )


def validate_info(info: Any) -> dict[str, Any]:
    """Check the server's observation and seed contract; any positive horizon is accepted."""
    if not isinstance(info, dict) or any(
        not isinstance(info.get(section), dict) for section in ("contract", "model", "seed")
    ):
        raise framing.WireError("info must contain contract, model and seed objects")
    expected = contract_info(info["contract"].get("horizon"))
    if (
        info.get("protocol_version") != PROTOCOL_VERSION
        or info.get("content_type") != CONTENT_TYPE
        or info["contract"] != expected
        or not info["model"].get("checkpoint")
    ):
        raise framing.WireError("server does not match the waypoint contract")
    seed = info["seed"]
    if seed != framing.seed_info(seed.get("seed_base"), request_override_allowed=False):
        raise framing.WireError("server seed derivation differs from this client's")
    return info


class WaypointClient(PolicyClient):
    """Client of a policy server that follows the waypoint contract."""

    def __init__(self, url: str, timeout_s: float = 120.0, health_timeout_s: float = 5.0):
        super().__init__(url, timeout_s=timeout_s, health_timeout_s=health_timeout_s)
        self._info = None

    def info(self, validate: bool = True) -> dict[str, Any]:
        """Read and retain the advertised horizon and seed derivation."""
        info = self._get_json("/info")
        if validate:
            try:
                validate_info(info)
            except (ValueError, TypeError) as error:
                raise PolicyClientError(f"incompatible waypoint server: {error}") from error
            self._info = info
        return info

    def infer(self, frames, frame_indices, instruction, episode_id, request_index) -> InferResponse:
        """Send the history frames and verify the response identity, seed and horizon."""
        request = validate_request(
            InferRequest(frames, frame_indices, instruction, episode_id, request_index)
        )
        info = self._info if self._info is not None else self.info()
        status, content_type, body = self._request(
            "POST", "/infer", encode_request(request), CONTENT_TYPE, self.timeout_s
        )
        self._raise_for_status(status, body, "/infer")
        if not content_type.startswith(CONTENT_TYPE):
            raise PolicyClientError("server returned the wrong waypoint content type")
        try:
            response = decode_response(body)
            validate_chunk(response.chunk, horizon=info["contract"]["horizon"])
        except framing.WireError as error:
            raise PolicyClientError(f"malformed waypoint response: {error}") from error
        expected = (
            episode_id,
            request_index,
            framing.derive_seed(episode_id, request_index, info["seed"]["seed_base"]),
        )
        if (response.episode_id, response.request_index, response.seed) != expected:
            raise PolicyClientError("server answered for a different request or sampling seed")
        return response
