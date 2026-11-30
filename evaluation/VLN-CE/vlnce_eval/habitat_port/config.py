# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Composing the VLN-CE task configs on habitat-lab 0.2.4: tasks, the camera, data paths.

Two tasks, each a yaml under ``vlnce_eval/configs`` that carries the protocol constants and
selects the ported measurements and dataset schema:

- ``r2r``: the agent and the actions of the official R2R-CE task (0.25 m / 15 deg / STOP,
  1.5 m x 0.1 m body, sliding on);
- ``rxr``: the English RxR-CE guide episodes with the R2R body and action set, the
  protocol of the published monocular baselines.

:func:`build_config` composes a yaml and sets what the yaml cannot know: absolute data paths
under the data root, the camera, the GPU, the episode allow-list, the step cap and the success
radius on every node that reads one (``success``, ``oracle_success``, ``ndtw``).
:func:`protocol_summary` reads the resulting protocol back for reports.

The agent, its actions, the success radius and the measures are the official ones. The camera
(:data:`CAMERA`) is not, and neither are the step caps the runner passes nor the RxR setup:
"Protocol" in the README of the evaluation lists the departures.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import habitat
from habitat.config import read_write
from habitat.config.default_structured_configs import ActionConfig
from omegaconf import DictConfig, OmegaConf

from vlnce_eval.habitat_port import datasets

BODY_POSE_ACTION = "body_pose"

CONFIG_DIR: Path = Path(__file__).resolve().parents[1] / "configs"
"""Directory of the task yamls; hydra is initialised on it by ``habitat.get_config``."""

DEFAULT_SPLIT = "val_unseen"
DEFAULT_MAX_EPISODE_STEPS = 500
"""Step cap of the official protocol; ``build_config`` writes it into every composed config."""
DEFAULT_SUCCESS_DISTANCE_M = 3.0
"""Success radius of the official protocol, in metres; the default of the ported measure
configs and the value ``build_config`` writes on every node that reads one."""


@dataclass(frozen=True)
class Camera:
    """A level monocular RGB camera: raster size, horizontal field of view and height above the
    agent's feet.
    """

    width: int
    height: int
    hfov: int
    height_m: float


CAMERA = Camera(width=720, height=720, hfov=120, height_m=0.88)
"""The camera every episode is rendered with."""


@dataclass(frozen=True)
class TaskSpec:
    """A task yaml and the dataset / ground-truth path templates under the data root."""

    name: str
    yaml: str
    dataset_type: str
    data_path: str
    gt_path: str

    @property
    def yaml_path(self) -> Path:
        return CONFIG_DIR / self.yaml


_R2R_DATA = "datasets/R2R_VLNCE_v1-3_preprocessed/{split}/{split}.json.gz"
_R2R_GT = "datasets/R2R_VLNCE_v1-3_preprocessed/{split}/{split}_gt.json.gz"
_RXR_DATA = "datasets/RxR_VLNCE_v0/{split}/{split}_{role}.json.gz"
_RXR_GT = "datasets/RxR_VLNCE_v0/{split}/{split}_{role}_gt.json.gz"

TASKS: dict[str, TaskSpec] = {
    "r2r": TaskSpec("r2r", "vlnce_r2r.yaml", datasets.R2R_DATASET_TYPE, _R2R_DATA, _R2R_GT),
    "rxr": TaskSpec("rxr", "vlnce_rxr.yaml", datasets.RXR_DATASET_TYPE, _RXR_DATA, _RXR_GT),
}

SUCCESS_DISTANCE_NODES: tuple = ("success", "oracle_success", "ndtw")
"""Measurement nodes that read ``success_distance``; habitat 0.2.4 has no task-level radius and
each node defaults to a different value when left alone (0.2 m for ``success``)."""


def build_config(
    task: str,
    split: str = DEFAULT_SPLIT,
    data_root: str | os.PathLike = "",
    *,
    episodes_allowed: Sequence[str | int] | None = None,
    max_steps: int = DEFAULT_MAX_EPISODE_STEPS,
    gpu_id: int = 0,
    body_camera: Any = None,
) -> DictConfig:
    """Compose the habitat config of ``task`` for ``split`` with the camera and data paths.

    Args:
        task: ``"r2r"`` or ``"rxr"`` (:data:`TASKS`).
        split: Dataset split; also the nDTW ground-truth split.
        data_root: Directory holding ``datasets/`` and ``scene_datasets/``.
        episodes_allowed: Episode ids to keep (compared as strings); ``None`` keeps the split.
        max_steps: Step cap of an episode (the official protocol: 500).
        gpu_id: ``habitat_sim_v0.gpu_device_id`` (nvidia-smi index when ``CUDA_VISIBLE_DEVICES``
            is unset).
        body_camera: A camera the caller carries on a body it moves itself (``width``,
            ``height``, ``hfov_deg``). Renders with its raster and field of view instead of the
            benchmark camera's, and adds the action that places the body and the camera at
            continuous poses (``VlnceEnv.place``).

    Returns:
        The composed, read-only habitat config (edit it under ``habitat.config.read_write``).

    Raises:
        ValueError: Unknown task, or no ``data_root``.
    """
    try:
        spec = TASKS[task]
    except KeyError:
        raise ValueError(f"unknown task {task!r}; known: {sorted(TASKS)}") from None
    if not str(data_root):
        raise ValueError(
            "data_root is required: the directory holding datasets/ and scene_datasets/"
        )
    root = Path(data_root)

    cfg = habitat.get_config(str(spec.yaml_path))
    with read_write(cfg):
        cfg.habitat.simulator.habitat_sim_v0.gpu_device_id = int(gpu_id)
        cfg.habitat.environment.max_episode_steps = int(max_steps)
        if body_camera is not None:
            cfg.habitat.task.actions[BODY_POSE_ACTION] = ActionConfig(type="BodyPoseAction")

        sensor = cfg.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor
        sensor.width = CAMERA.width if body_camera is None else int(body_camera.width)
        sensor.height = CAMERA.height if body_camera is None else int(body_camera.height)
        # The simulator takes whole degrees.
        sensor.hfov = CAMERA.hfov if body_camera is None else round(body_camera.hfov_deg)
        sensor.position = [0.0, CAMERA.height_m, 0.0]
        sensor.orientation = [0.0, 0.0, 0.0]

        ds = cfg.habitat.dataset
        ds.type = spec.dataset_type
        ds.split = split
        ds.data_path = str(root / spec.data_path)
        ds.scenes_dir = str(root / "scene_datasets")
        if episodes_allowed is not None:
            ds.episodes_allowed = [str(episode_id) for episode_id in episodes_allowed]

        meas = cfg.habitat.task.measurements
        meas.ndtw.split = split
        meas.ndtw.gt_path = str(root / spec.gt_path)
        for node in SUCCESS_DISTANCE_NODES:
            meas[node].success_distance = DEFAULT_SUCCESS_DISTANCE_M
    return cfg


def protocol_summary(config: DictConfig) -> dict[str, Any]:
    """The protocol a composed config encodes, as plain Python values.

    The first four entries are the constants every VLN-CE number depends on (step cap, success
    radius, forward step, turn angle); the rest describe the action set, measures, body,
    sliding, camera, dataset and episode iteration.
    """
    hab = config.habitat
    sim = hab.simulator
    agent = sim.agents[sim.agents_order[0]]
    sensor = agent.sim_sensors.rgb_sensor
    meas = hab.task.measurements
    ds = OmegaConf.to_container(hab.dataset, resolve=True)
    assert isinstance(ds, dict)
    allowed = ds.get("episodes_allowed", ["*"])
    return {
        "max_episode_steps": int(hab.environment.max_episode_steps),
        "success_distance_m": {
            node: float(meas[node].success_distance)
            for node in SUCCESS_DISTANCE_NODES
            if node in meas
        },
        "forward_step_size_m": float(sim.forward_step_size),
        "turn_angle_deg": float(sim.turn_angle),
        "tilt_angle_deg": float(sim.tilt_angle),
        "action_space_config": str(sim.action_space_config),
        "actions": list(hab.task.actions.keys()),
        "task_type": str(hab.task.type),
        "measurements": list(meas.keys()),
        "ndtw": {
            "split": str(meas.ndtw.split),
            "gt_path": str(meas.ndtw.gt_path),
            "fdtw": bool(meas.ndtw.fdtw),
        },
        "agent_height_m": float(agent.height),
        "agent_radius_m": float(agent.radius),
        "allow_sliding": bool(sim.habitat_sim_v0.allow_sliding),
        "gpu_device_id": int(sim.habitat_sim_v0.gpu_device_id),
        "camera": {
            "width": int(sensor.width),
            "height": int(sensor.height),
            "hfov": int(sensor.hfov),
            "position": [float(v) for v in sensor.position],
            "orientation": [float(v) for v in sensor.orientation],
        },
        "dataset": {
            "type": ds["type"],
            "split": ds["split"],
            "data_path": ds["data_path"],
            "scenes_dir": ds["scenes_dir"],
            "roles": ds.get("roles"),
            "languages": ds.get("languages"),
            "episodes_allowed": "*" if "*" in allowed else len(allowed),
        },
        "iterator_options": {
            key: hab.environment.iterator_options[key]
            for key in ("cycle", "shuffle", "group_by_scene", "max_scene_repeat_steps")
        },
    }
