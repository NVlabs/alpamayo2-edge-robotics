# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from alpamayo2_edge_robotics.config import Alpamayo2EdgeRoboticsConfig


def test_configuration_survives_a_save_and_load(config, tmp_path):
    config.save_pretrained(tmp_path)
    loaded = Alpamayo2EdgeRoboticsConfig.from_pretrained(tmp_path)
    assert loaded.to_dict() == config.to_dict()
    assert loaded.vlm_config.model_type == "cosmos3_edge"
    assert loaded.expert_config.hidden_size == 32


def test_embodiments_are_looked_up_by_name(config):
    assert config.num_embodiments == 2
    assert config.embodiment_id("offroad") == 1
    with pytest.raises(ValueError, match="indoor"):
        config.embodiment_id(None)
    with pytest.raises(ValueError, match="rover"):
        config.embodiment_id("rover")
    assert Alpamayo2EdgeRoboticsConfig(embodiment_names=["rover"]).embodiment_id(None) == 0


@pytest.mark.parametrize(
    "change",
    [
        {"action_std": [[0.4, 0.0, 0.5], [7.0, 2.0, 0.3]]},
        {"action_mean": [[0.5, 0.0, 0.0]]},
        {"action_interval_s": [0.0]},
        {"action_interval_s": [0.0, -0.5]},
        {"embodiment_names": ["indoor", "indoor"]},
        {"action_horizon": 0},
        {"pose_history_horizon": -1},
    ],
)
def test_inconsistent_settings_are_refused(config, change):
    with pytest.raises(ValueError):
        Alpamayo2EdgeRoboticsConfig(**{**config.to_dict(), **change})
