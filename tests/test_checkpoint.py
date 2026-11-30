# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from alpamayo2_edge_robotics.checkpoint import (
    REQUIRED_FILES,
    checkpoint_files,
    resolve_checkpoint,
    validate_checkpoint,
)

INDEX = "model.safetensors.index.json"


def checkpoint_layout(path):
    path.mkdir()
    for name in REQUIRED_FILES:
        (path / name).write_text("{}")
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"vlm.weight": "model-00001-of-00001.safetensors"}})
    )
    (path / "model-00001-of-00001.safetensors").touch()
    return path


def test_a_complete_local_checkpoint_resolves_to_its_directory(tmp_path):
    checkpoint = checkpoint_layout(tmp_path / "checkpoint")
    assert resolve_checkpoint(checkpoint) == checkpoint


def test_a_missing_local_path_is_not_looked_up_on_the_hub(tmp_path):
    with pytest.raises(FileNotFoundError, match="Checkpoint directory not found"):
        resolve_checkpoint(tmp_path / "missing")


@pytest.mark.parametrize("name", ["tokenizer.json", "model-00001-of-00001.safetensors"])
def test_a_missing_file_is_named(tmp_path, name):
    checkpoint = checkpoint_layout(tmp_path / "checkpoint")
    (checkpoint / name).unlink()
    with pytest.raises(FileNotFoundError, match=name):
        validate_checkpoint(checkpoint)


def test_the_shards_of_the_index_are_listed_once_after_the_required_files(tmp_path):
    checkpoint = checkpoint_layout(tmp_path / "checkpoint")
    shards = ["model-00002-of-00002.safetensors", "model-00001-of-00002.safetensors"]
    weight_map = {"vlm.weight": shards[0], "vlm.bias": shards[0], "expert.weight": shards[1]}
    (checkpoint / INDEX).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    assert checkpoint_files(checkpoint) == [*REQUIRED_FILES, *sorted(shards)]


@pytest.mark.parametrize(
    "index",
    [
        "{}",
        "[]",
        '{"weight_map": {}}',
        '{"weight_map": ["model-00001-of-00001.safetensors"]}',
        '{"weight_map": {"vlm.weight": 1}}',
        '{"weight_map": {"vlm.weight": "model-00001-of-00001.safetensors"}',
        "",
    ],
)
def test_a_malformed_index_is_refused_in_one_sentence(tmp_path, index):
    checkpoint = checkpoint_layout(tmp_path / "checkpoint")
    (checkpoint / INDEX).write_text(index)
    for check in (checkpoint_files, validate_checkpoint, resolve_checkpoint):
        with pytest.raises(ValueError) as refused:
            check(checkpoint)
        sentence = str(refused.value)
        assert sentence.startswith(f"Malformed checkpoint index {checkpoint / INDEX}: ")
        assert "\n" not in sentence
