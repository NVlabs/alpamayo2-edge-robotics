# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
#
# Portions of this file are ported from VLN-CE, https://github.com/jacobkrantz/VLN-CE,
# Copyright (c) 2020 Jacob Krantz, Erik Wijmans, Arjun Majumdar, Dhruv Batra, Stefan Lee, under
# the MIT License. THIRD_PARTY_NOTICES.md in evaluation/VLN-CE has the license text.
"""The VLN-CE measures on habitat-lab 0.2.4: path length, oracle error / success, nDTW, SDTW
and the step count, plus their hydra structured configs.

The classes are the official VLN-CE ``habitat_extensions/measures.py`` ones (jacobkrantz/VLN-CE
at commit 729d141b): formulas, metric keys (``cls_uuid``), the strictness of every
comparison and the ``float`` casts are unchanged, so the values are the values the official
evaluation produces. The configs are OmegaConf structured nodes in hydra's ``ConfigStore`` so a
task yaml can select them with ``- /habitat/task/measurements: [path_length, ..., steps_taken]``.
habitat-lab's own ``distance_to_goal`` / ``success`` / ``spl`` complete the metric set; their 0.2.4
bodies equal the 0.1.7 ones the official numbers were computed with.

Six edits against the official file, and one invariant:

1. imports of ``pickle``, ``dtw``, yacs ``Config``, ``cv2``, ``maps``, ``fog_of_war`` and the
   dataset module replaced by ``gzip``, ``json``, numpy, ``fastdtw`` and habitat core (the former
   do not exist in the 0.2.4 environment);
2. ``config.SUCCESS_DISTANCE`` / ``FDTW`` / ``GT_PATH`` / ``SPLIT`` read as the lower-case fields of
   the structured configs;
3. ground-truth lookups use ``str(episode.episode_id)`` because the native R2R loader keeps integer
   ids while the ground-truth files are keyed by strings;
4. the RxR annotation roles are a module constant instead of an import of the dataset module;
5. ``fdtw: false`` raises ``NotImplementedError`` (the exact ``dtw`` package is absent; every
   published number uses ``fastdtw``);
6. ``WaypointRewardMeasure``, ``TopDownMapVLNCE`` and ``OracleSPL`` are not ported (reward, video
   and a measure no shipped evaluation yaml lists);
7. (invariant) metric keys, the strict ``<`` in ``OracleSuccess``, the ``float`` casts and the
   duplicate-position drop in ``NDTW`` are unchanged.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
from fastdtw import fastdtw
from habitat.config.default_structured_configs import MeasurementConfig
from habitat.core.embodied_task import EmbodiedTask, Measure
from habitat.core.registry import registry
from habitat.core.simulator import Simulator
from habitat.tasks.nav.nav import DistanceToGoal, Success
from hydra.core.config_store import ConfigStore

from vlnce_eval.habitat_port.config import DEFAULT_SUCCESS_DISTANCE_M

if TYPE_CHECKING:
    from omegaconf import DictConfig

ANNOTATION_ROLES: tuple = ("guide", "follower")
"""RxR annotation roles; a ``gt_path`` containing ``{role}`` is loaded once per role and merged."""


def euclidean_distance(
    pos_a: Sequence[float] | np.ndarray, pos_b: Sequence[float] | np.ndarray
) -> float:
    return np.linalg.norm(np.array(pos_b) - np.array(pos_a), ord=2)


@registry.register_measure
class PathLength(Measure):
    """Path Length (PL): the summed Euclidean distance between consecutive agent positions.

    STOP and turns in place add nothing because the position does not change.
    """

    cls_uuid: str = "path_length"

    def __init__(self, sim: Simulator, *args: Any, **kwargs: Any) -> None:
        self._sim = sim
        super().__init__(**kwargs)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def reset_metric(self, *args: Any, **kwargs: Any) -> None:
        self._previous_position = self._sim.get_agent_state().position
        self._metric = 0.0

    def update_metric(self, *args: Any, **kwargs: Any) -> None:
        current_position = self._sim.get_agent_state().position
        self._metric += euclidean_distance(current_position, self._previous_position)
        self._previous_position = current_position


@registry.register_measure
class OracleNavigationError(Measure):
    """Oracle Navigation Error (ONE): the minimum ``distance_to_goal`` over the whole path.

    The start pose counts: the measure is updated once inside ``reset_metric``.
    """

    cls_uuid: str = "oracle_navigation_error"

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def reset_metric(self, *args: Any, task: EmbodiedTask, **kwargs: Any) -> None:
        task.measurements.check_measure_dependencies(self.uuid, [DistanceToGoal.cls_uuid])
        self._metric = float("inf")
        self.update_metric(task=task)

    def update_metric(self, *args: Any, task: EmbodiedTask, **kwargs: Any) -> None:
        distance_to_target = task.measurements.measures[DistanceToGoal.cls_uuid].get_metric()
        self._metric = min(self._metric, distance_to_target)


@registry.register_measure
class OracleSuccess(Measure):
    """Oracle Success Rate (OSR): 1 once ``distance_to_goal`` has been strictly below
    ``success_distance`` at any point of the path (the start pose included), sticky afterwards.
    """

    cls_uuid: str = "oracle_success"

    def __init__(self, *args: Any, config: DictConfig, **kwargs: Any) -> None:
        self._config = config
        super().__init__()

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def reset_metric(self, *args: Any, task: EmbodiedTask, **kwargs: Any) -> None:
        task.measurements.check_measure_dependencies(self.uuid, [DistanceToGoal.cls_uuid])
        self._metric = 0.0
        self.update_metric(task=task)

    def update_metric(self, *args: Any, task: EmbodiedTask, **kwargs: Any) -> None:
        d = task.measurements.measures[DistanceToGoal.cls_uuid].get_metric()
        self._metric = float(self._metric or d < self._config.success_distance)


@registry.register_measure
class StepsTaken(Measure):
    """Number of actions taken in the episode; STOP counts, the reset does not."""

    cls_uuid: str = "steps_taken"

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def reset_metric(self, *args: Any, **kwargs: Any) -> None:
        self._metric = 0.0

    def update_metric(self, *args: Any, **kwargs: Any) -> None:
        self._metric += 1.0


@registry.register_measure
class NDTW(Measure):
    """Normalized Dynamic Time Warping (nDTW, arXiv 1907.05446) of the agent path against the
    ground-truth ``locations`` of the episode.

    ``exp(-DTW / (len(gt) * success_distance))`` with Euclidean point costs on 3-D positions; a
    position is appended only when it differs from the previous one, so STOP and turns in place
    add no point. The ground truth is read once at construction from ``gt_path`` formatted with
    ``split`` (and once per annotation role when the path contains ``{role}``; the role files
    have disjoint ids), and indexed by ``str(episode.episode_id)``.
    """

    cls_uuid: str = "ndtw"

    def __init__(self, *args: Any, sim: Simulator, config: DictConfig, **kwargs: Any) -> None:
        self._sim = sim
        self._config = config
        if not config.fdtw:
            raise NotImplementedError(
                "exact DTW (fdtw: false) is not available in this environment; the official "
                "evaluation uses fastdtw (fdtw: true)"
            )
        self.dtw_func = fastdtw

        if "{role}" in config.gt_path:
            self.gt_json = {}
            for role in ANNOTATION_ROLES:
                with gzip.open(config.gt_path.format(split=config.split, role=role), "rt") as f:
                    self.gt_json.update(json.load(f))
        else:
            with gzip.open(config.gt_path.format(split=config.split), "rt") as f:
                self.gt_json = json.load(f)

        super().__init__()

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def reset_metric(self, *args: Any, episode: Any, **kwargs: Any) -> None:
        self.locations = []
        self.gt_locations = self.gt_json[str(episode.episode_id)]["locations"]
        self.update_metric()

    def update_metric(self, *args: Any, **kwargs: Any) -> None:
        current_position = self._sim.get_agent_state().position.tolist()
        if len(self.locations) == 0:
            self.locations.append(current_position)
        else:
            if current_position == self.locations[-1]:
                return
            self.locations.append(current_position)

        dtw_distance = self.dtw_func(self.locations, self.gt_locations, dist=euclidean_distance)[0]

        nDTW = np.exp(-dtw_distance / (len(self.gt_locations) * self._config.success_distance))
        self._metric = nDTW


@registry.register_measure
class SDTW(Measure):
    """Success-weighted nDTW: ``success * ndtw``."""

    cls_uuid: str = "sdtw"

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def reset_metric(self, *args: Any, task: EmbodiedTask, **kwargs: Any) -> None:
        task.measurements.check_measure_dependencies(self.uuid, [NDTW.cls_uuid, Success.cls_uuid])
        self.update_metric(task=task)

    def update_metric(self, *args: Any, task: EmbodiedTask, **kwargs: Any) -> None:
        ep_success = task.measurements.measures[Success.cls_uuid].get_metric()
        nDTW = task.measurements.measures[NDTW.cls_uuid].get_metric()
        self._metric = ep_success * nDTW


# ---------------------------------------------------------------------------------------------
# Structured configs. Defaults are the official ones (``habitat_extensions/config/default.py``):
# fastdtw on, the protocol's success radius, the R2R-CE ground-truth path template.
# ---------------------------------------------------------------------------------------------


@dataclass
class PathLengthMeasurementConfig(MeasurementConfig):
    type: str = "PathLength"


@dataclass
class OracleNavigationErrorMeasurementConfig(MeasurementConfig):
    type: str = "OracleNavigationError"


@dataclass
class OracleSuccessMeasurementConfig(MeasurementConfig):
    type: str = "OracleSuccess"
    success_distance: float = DEFAULT_SUCCESS_DISTANCE_M


@dataclass
class StepsTakenMeasurementConfig(MeasurementConfig):
    type: str = "StepsTaken"


@dataclass
class NDTWMeasurementConfig(MeasurementConfig):
    """``split`` must equal ``habitat.dataset.split``; the task yamls and ``build_config`` set
    both from one value because hydra does not couple them on its own.
    """

    type: str = "NDTW"
    split: str = "val_seen"
    fdtw: bool = True
    gt_path: str = "data/datasets/R2R_VLNCE_v1-3_preprocessed/{split}/{split}_gt.json.gz"
    success_distance: float = DEFAULT_SUCCESS_DISTANCE_M


@dataclass
class SDTWMeasurementConfig(MeasurementConfig):
    type: str = "SDTW"


MEASUREMENT_CONFIGS: dict[str, type[MeasurementConfig]] = {
    "path_length": PathLengthMeasurementConfig,
    "oracle_navigation_error": OracleNavigationErrorMeasurementConfig,
    "oracle_success": OracleSuccessMeasurementConfig,
    "ndtw": NDTWMeasurementConfig,
    "sdtw": SDTWMeasurementConfig,
    "steps_taken": StepsTakenMeasurementConfig,
}
"""ConfigStore option name -> node, group ``habitat/task/measurements``, package
``habitat.task.measurements.<name>``: the same layout habitat uses for ``success`` and ``spl``."""

MEASURE_UUIDS: list[str] = [
    DistanceToGoal.cls_uuid,
    Success.cls_uuid,
    "spl",
    PathLength.cls_uuid,
    OracleNavigationError.cls_uuid,
    OracleSuccess.cls_uuid,
    NDTW.cls_uuid,
    SDTW.cls_uuid,
    StepsTaken.cls_uuid,
]
"""Metric keys of a composed task, in the order the task yamls list the measurements. The order
satisfies the dependencies habitat checks at reset: ``success`` and ``spl`` after
``distance_to_goal``, the oracle measures after ``distance_to_goal``, ``sdtw`` after ``ndtw`` and
``success``."""


def register_measurement_configs() -> None:
    """Store the measurement config nodes in hydra's ``ConfigStore``.

    Storing the same node again replaces an identical entry, so calling this more than once is
    harmless; it runs at import so that any yaml composed afterwards can select the options.
    """
    store = ConfigStore.instance()
    for name, node in MEASUREMENT_CONFIGS.items():
        store.store(
            package=f"habitat.task.measurements.{name}",
            group="habitat/task/measurements",
            name=name,
            node=node,
        )


register_measurement_configs()
