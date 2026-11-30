# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve self-contained checkpoints and refuse partial weight loads."""

import json
import re
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open

REQUIRED_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
)
OVERRIDING_FILES = (
    "model.safetensors",
    "chat_template.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "additional_chat_templates",
    "adapter_config.json",
)
"""Transformers loads each of these, when present, in place of or on top of a required file;
``adapter_config.json`` where the PEFT library is installed."""
_REPOSITORY_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+", re.ASCII)


def checkpoint_files(path: Path) -> list[str]:
    """Names of the files a checkpoint is loaded from: ``REQUIRED_FILES``, then the weight shards
    that its index names.

    Raises:
        ValueError: The index is not a JSON object whose ``weight_map`` gives the weight shard
            of each parameter.
    """
    index = path / "model.safetensors.index.json"
    if not index.is_file():
        return list(REQUIRED_FILES)
    try:
        content = json.loads(index.read_text())
    except ValueError as error:
        raise ValueError(f"Malformed checkpoint index {index}: not JSON ({error})") from None
    weight_map = content.get("weight_map") if isinstance(content, dict) else None
    if (
        not isinstance(weight_map, dict)
        or not weight_map
        or not all(isinstance(shard, str) for shard in weight_map.values())
    ):
        raise ValueError(
            f'Malformed checkpoint index {index}: "weight_map" must be a non-empty object that '
            "maps each parameter to the name of its weight file"
        )
    return [*REQUIRED_FILES, *sorted(set(weight_map.values()))]


def validate_checkpoint(path: Path) -> None:
    """Check that the configuration, processor, tokenizer and every weight shard are present,
    and that no other file would be loaded in their place.
    """
    missing = [name for name in checkpoint_files(path) if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete checkpoint at {path}: {', '.join(missing)}")
    overriding = [name for name in OVERRIDING_FILES if (path / name).exists()]
    if overriding:
        raise ValueError(
            f"Ambiguous checkpoint at {path}: {', '.join(overriding)} would be loaded in place "
            "of or on top of the required files, and must not be in the directory"
        )


def resolve_checkpoint(
    model_id: str | Path,
    revision: str | None = None,
    cache_dir: str | None = None,
    local_files_only: bool = False,
) -> Path:
    """Return the local directory of a checkpoint given as a path or a Hugging Face repository.

    A name of the form ``owner/name`` that is not an existing directory is taken for a
    repository id and downloaded from the Hugging Face Hub: at ``revision``, or at the
    repository's latest commit when that is None, so the download is then not pinned. Any
    other name that is not an existing directory is an error.
    """
    path = Path(model_id).expanduser()
    if not path.exists():
        if not _REPOSITORY_ID.fullmatch(str(model_id)):
            raise FileNotFoundError(f"Checkpoint directory not found: {path}")
        from huggingface_hub import snapshot_download

        try:
            path = Path(
                snapshot_download(
                    str(model_id),
                    revision=revision,
                    allow_patterns=["*.json", "*.jinja", "*.safetensors"],
                    cache_dir=cache_dir,
                    local_files_only=local_files_only,
                )
            )
        except Exception as error:
            error.add_note(
                f"{str(model_id)!r} is not an existing directory, so it was looked up as a "
                "Hugging Face repository"
            )
            raise
    validate_checkpoint(path)
    return path.resolve()


def _damaged(weight_file: Path) -> bool:
    """Whether a safetensors file has no readable header or is not as long as it states."""
    try:
        with safe_open(weight_file, framework="np"):
            return False
    except SafetensorError:
        return True


def load_model(
    checkpoint: str | Path,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
):
    """Load every trained parameter of a local checkpoint, or fail."""
    from alpamayo2_edge_robotics.models.alpamayo2_edge_robotics import Alpamayo2EdgeRobotics

    try:
        model, info = Alpamayo2EdgeRobotics.from_pretrained(
            str(checkpoint),
            dtype=dtype,
            attn_implementation=attn_implementation,
            local_files_only=True,
            output_loading_info=True,
        )
    except SafetensorError as error:
        damaged = [
            file.name for file in sorted(Path(checkpoint).glob("*.safetensors")) if _damaged(file)
        ]
        if not damaged:
            raise
        raise OSError(
            f"Incomplete checkpoint at {checkpoint}: {', '.join(damaged)} is truncated or "
            f"damaged ({error}). Copy or download it again"
        ) from error
    problems = {
        name: info[name]
        for name in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if info.get(name)
    }
    if problems:
        raise RuntimeError(f"Checkpoint did not load completely: {problems}")
    return model.to(device).eval()
