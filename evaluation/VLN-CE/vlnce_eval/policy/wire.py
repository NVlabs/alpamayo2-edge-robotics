# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Framing, field checks and seed derivation shared by the policy server and its client.

Both directions use one framing: a 4-byte big-endian length, a UTF-8 JSON header of that
length, then the raw bytes of one array the header describes. Pixels in JSON would be slow and
floats in JSON are not guaranteed to survive bit for bit, so the arrays travel raw. Everything
here needs only the standard library and runs on Python 3.9, because the client lives inside
the habitat interpreter (no torch, no requests).

The sampling seed of a request is a pure function of ``(episode_id, request_index)`` and the
server's ``seed_base`` (:func:`derive_seed`), so a rerun of an evaluation reproduces every
chunk bit for bit on the same attention kernel and GPU model.
"""

from __future__ import annotations

import hashlib
import json
import struct
from typing import Any

PROTOCOL_VERSION: int = 1

HEADER_LENGTH_FORMAT: str = ">I"
MAX_HEADER_BYTES: int = 1 << 20
MAX_BODY_BYTES: int = 64 << 20
MAX_EPISODE_ID_CHARS: int = 256
MAX_INSTRUCTION_CHARS: int = 4096
"""Wire-level sanity bound; the packer enforces the real limit in prompt tokens."""

SEED_MODULUS: int = 1 << 63
"""Seeds stay below 2**63 so ``torch.Generator.manual_seed`` accepts them."""


class WireError(ValueError):
    """A body or a field does not follow the wire format."""


# --- seeds ------------------------------------------------------------------------------------


def _request_hash(episode_id: str, request_index: int) -> int:
    digest = hashlib.blake2b(f"{episode_id}\x1f{request_index}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def derive_seed(episode_id: str, request_index: int, seed_base: int = 0) -> int:
    r"""Seed of one request: ``(seed_base + h) mod 2**63``, ``h`` the 8-byte BLAKE2b digest of
    ``f"{episode_id}\x1f{request_index}"`` (UTF-8) read as a little-endian unsigned integer.

    The unit separator keeps ``("1", 23)`` and ``("12", 3)`` apart. ``seed_base`` shifts every
    seed of a run by the same amount, which is how an independent second pass over the same
    episodes is drawn without changing the hash.
    """
    validate_episode_id(episode_id)
    validate_request_index(request_index)
    validate_seed_base(seed_base)
    return (seed_base + _request_hash(episode_id, request_index)) % SEED_MODULUS


def seed_hash_description() -> str:
    """One-line statement of the derivation, published by ``/info``."""
    return (
        "(seed_base + uint64_le(blake2b(episode_id + '\\x1f' + str(request_index), "
        "digest_size=8))) mod 2**63"
    )


def seed_info(seed_base: int, request_override_allowed: bool = True) -> dict:
    return {
        "hash": seed_hash_description(),
        "seed_base": validate_seed_base(seed_base),
        "modulus": SEED_MODULUS,
        "request_override_allowed": bool(request_override_allowed),
    }


# --- field validation -------------------------------------------------------------------------


def validate_episode_id(episode_id: Any) -> str:
    if not isinstance(episode_id, str) or not episode_id:
        raise WireError("episode_id must be a non-empty string")
    if len(episode_id) > MAX_EPISODE_ID_CHARS:
        raise WireError(f"episode_id longer than {MAX_EPISODE_ID_CHARS} characters")
    return episode_id


def validate_request_index(request_index: Any) -> int:
    if isinstance(request_index, bool) or not isinstance(request_index, int):
        raise WireError("request_index must be an integer")
    if request_index < 0:
        raise WireError("request_index must be non-negative")
    return request_index


def validate_instruction(instruction: Any) -> str:
    if not isinstance(instruction, str) or not instruction.strip():
        raise WireError("instruction must be a non-empty string")
    if len(instruction) > MAX_INSTRUCTION_CHARS:
        raise WireError(f"instruction longer than {MAX_INSTRUCTION_CHARS} characters")
    return instruction


def validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise WireError("seed must be an integer")
    if not 0 <= seed < SEED_MODULUS:
        raise WireError(f"seed must lie in [0, {SEED_MODULUS})")
    return seed


def validate_seed_base(seed_base: Any) -> int:
    if isinstance(seed_base, bool) or not isinstance(seed_base, int):
        raise WireError("seed_base must be an integer")
    if not 0 <= seed_base < SEED_MODULUS:
        raise WireError(f"seed_base must lie in [0, {SEED_MODULUS})")
    return seed_base


# --- framing ----------------------------------------------------------------------------------


def encode_frame(header: dict, payload: bytes) -> bytes:
    """``>I`` header length, UTF-8 JSON header, payload bytes."""
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise WireError("header too large")
    return struct.pack(HEADER_LENGTH_FORMAT, len(header_bytes)) + header_bytes + payload


def decode_frame(body: bytes) -> tuple:
    """Split a body into its JSON header (a dict) and the payload bytes.

    Raises:
        WireError: Body too short or too long, header length out of range, header not a JSON
            object, or protocol version mismatch.
    """
    prefix = struct.calcsize(HEADER_LENGTH_FORMAT)
    if not isinstance(body, (bytes, bytearray, memoryview)):
        raise WireError("body must be bytes")
    if len(body) > MAX_BODY_BYTES:
        raise WireError(f"body of {len(body)} bytes exceeds {MAX_BODY_BYTES}")
    if len(body) < prefix:
        raise WireError("body shorter than the header length prefix")
    body = bytes(body)
    (header_length,) = struct.unpack(HEADER_LENGTH_FORMAT, body[:prefix])
    if header_length > MAX_HEADER_BYTES or prefix + header_length > len(body):
        raise WireError(f"header length {header_length} does not fit the body")
    try:
        header = json.loads(body[prefix : prefix + header_length].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WireError(f"header is not UTF-8 JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise WireError("header must be a JSON object")
    if header.get("protocol_version") != PROTOCOL_VERSION:
        raise WireError(
            f"protocol_version {header.get('protocol_version')!r} != {PROTOCOL_VERSION}"
        )
    return header, body[prefix + header_length :]
