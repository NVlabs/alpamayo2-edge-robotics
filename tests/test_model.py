# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from conftest import action_inputs, row

from alpamayo2_edge_robotics.checkpoint import load_model


def test_sampling_follows_the_seed(model, inputs):
    conditioning = action_inputs([0, 1], [0.0, 0.5])

    def sample(seed):
        generator = torch.Generator().manual_seed(seed)
        return model.sample_actions(inputs, conditioning, generator=generator)

    actions = sample(7)
    assert actions.shape == (2, model.config.action_horizon, 3) and actions.dtype == torch.float32
    assert torch.isfinite(actions).all()
    assert torch.equal(actions, sample(7))
    assert not torch.equal(actions, sample(8))


def test_a_prompt_gives_the_same_waypoints_alone_and_in_a_padded_batch(model, inputs):
    # Zero temperature starts every row from the same point, whatever the batch size.
    conditioning = action_inputs([0, 1], [0.0, 0.5])
    together = model.sample_actions(inputs, conditioning, temperature=0.0)
    for index, (embodiment, interval) in enumerate([(0, 0.0), (1, 0.5)]):
        alone = model.sample_actions(
            row(inputs, index), action_inputs([embodiment], [interval]), temperature=0.0
        )
        assert torch.allclose(together[index], alone[0], atol=1e-5)


def test_embodiment_changes_the_waypoints(model, inputs):
    indoor = model.sample_actions(row(inputs, 0), action_inputs([0], [0.0]), temperature=0.0)
    offroad = model.sample_actions(row(inputs, 0), action_inputs([1], [0.5]), temperature=0.0)
    assert not torch.allclose(indoor, offroad)


def test_only_measured_poses_condition_the_waypoints(model, inputs):
    prompt = row(inputs, 0)
    conditioning = action_inputs([1], [0.5])
    without = model.sample_actions(prompt, conditioning, temperature=0.0)
    conditioning.pose_history[0, -1] = torch.tensor([-1.0, 0.2, 0.1])
    assert torch.equal(without, model.sample_actions(prompt, conditioning, temperature=0.0))
    conditioning.pose_history_mask[0, -1] = True
    conditioning.pose_history_time_mask[0, -1] = True
    assert not torch.allclose(without, model.sample_actions(prompt, conditioning, temperature=0.0))


def test_conditioning_of_the_wrong_shape_is_refused(model, inputs):
    conditioning = action_inputs([0, 1], [0.0, 0.5])
    conditioning.pose_history = conditioning.pose_history[:, :-1]
    with pytest.raises(ValueError, match="pose_history"):
        model.sample_actions(inputs, conditioning)


def test_a_saved_model_loads_completely_and_samples_the_same(model, inputs, tmp_path):
    conditioning = action_inputs([0, 1], [0.0, 0.5])
    model.save_pretrained(tmp_path)
    loaded = load_model(tmp_path, device="cpu", dtype=torch.float32)
    assert torch.equal(
        model.sample_actions(inputs, conditioning, temperature=0.0),
        loaded.sample_actions(inputs, conditioning, temperature=0.0),
    )


def test_an_incomplete_weight_file_is_refused(model, tmp_path):
    del model.expert.action_out_proj
    model.save_pretrained(tmp_path)
    with pytest.raises(RuntimeError, match="action_out_proj"):
        load_model(tmp_path, device="cpu", dtype=torch.float32)
