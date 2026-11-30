# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ported measures on scripted trajectories with hand-computed expectations, no simulator.

The real measure classes (habitat's ``DistanceToGoal`` / ``Success`` / ``SPL`` and the ported
ones) run inside a real ``Measurements`` through the ``reset_measures`` / ``update_measures``
calls ``habitat.Env`` makes. Only the simulator and the task are fakes: the agent position is
scripted and the geodesic distance is the straight-line distance to the goal, or ``inf`` for an
unreachable goal. One scenario per formula path: success, an overshoot past the goal, arrival
without ``stop``, the success radius boundary, a non-trivial nDTW cost and an unreachable goal.
"""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence, Tuple

import numpy as np
import pytest
from habitat.config.default_structured_configs import (
    DistanceToGoalMeasurementConfig,
    SPLMeasurementConfig,
    SuccessMeasurementConfig,
)
from habitat.core.embodied_task import Measurements
from habitat.tasks.nav.nav import SPL, DistanceToGoal, NavigationEpisode, NavigationGoal, Success
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
from vlnce_eval.habitat_port.env import apply_unreachable_rule
from vlnce_eval.habitat_port.measures import (
    MEASURE_UUIDS,
    MEASUREMENT_CONFIGS,
    NDTW,
    SDTW,
    NDTWMeasurementConfig,
    OracleNavigationError,
    OracleNavigationErrorMeasurementConfig,
    OracleSuccess,
    OracleSuccessMeasurementConfig,
    PathLength,
    PathLengthMeasurementConfig,
    SDTWMeasurementConfig,
    StepsTaken,
    StepsTakenMeasurementConfig,
    register_measurement_configs,
)

SUCCESS_DISTANCE = 3.0
STEP = 0.25
SPLIT = "val_unseen"
Point = Tuple[float, float, float]


@dataclass
class Scenario:
    """A scripted episode: the position after every action, the goal, the nDTW ground truth."""

    name: str
    episode_id: int | str
    start: Point
    goal: Point
    steps: list[tuple[str, Point]]
    gt_locations: list[list[float]]
    reachable: bool = True
    expected: dict[str, float] = field(default_factory=dict)

    @property
    def positions(self) -> list[Point]:
        return [self.start] + [position for _, position in self.steps]


def _line(n_points: int, x0: float = 0.0, step: float = STEP, z: float = 0.0) -> list[list[float]]:
    return [[x0 + i * step, 0.0, z] for i in range(n_points)]


def _forward_steps(n: int, x0: float = 0.0, z: float = 0.0) -> list[tuple[str, Point]]:
    return [("move_forward", (x0 + (i + 1) * STEP, 0.0, z)) for i in range(n)]


def _hold(action: str, n: int, position: Point) -> list[tuple[str, Point]]:
    return [(action, position)] * n


def _stop(position: Point) -> list[tuple[str, Point]]:
    return [("stop", position)]


GOAL_5M: Point = (5.0, 0.0, 0.0)
START: Point = (0.0, 0.0, 0.0)
GT_TO_GOAL = _line(21)  # start + 20 forward steps of 0.25 m end on the goal
GT_TINY = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
SHIFT = 0.5


def scenarios() -> list[Scenario]:
    reach = _forward_steps(18)  # 18 x 0.25 m = 4.5 m: 0.5 m short of the goal
    at_4p5: Point = (4.5, 0.0, 0.0)
    return [
        Scenario(
            "straight_to_goal_stop",
            1,
            START,
            GOAL_5M,
            reach + _stop(at_4p5),
            _line(19),
            expected={
                "distance_to_goal": 0.5,
                "success": 1.0,
                "spl": 1.0,
                "path_length": 4.5,
                "oracle_navigation_error": 0.5,
                "oracle_success": 1.0,
                "ndtw": 1.0,
                "sdtw": 1.0,
                "steps_taken": 19.0,
            },
        ),
        # Through the goal and 3 m past it: no success, yet the oracle measures keep the pass.
        Scenario(
            "overshoot_stop_3m_past",
            2,
            START,
            GOAL_5M,
            _forward_steps(32) + _stop((8.0, 0.0, 0.0)),
            GT_TO_GOAL,
            expected={
                "distance_to_goal": 3.0,
                "success": 0.0,
                "spl": 0.0,
                "path_length": 8.0,
                "oracle_navigation_error": 0.0,
                "oracle_success": 1.0,
                "sdtw": 0.0,
                "steps_taken": 33.0,
            },
        ),
        # Inside the radius without ``stop``: success needs the call; the cap ends the episode.
        Scenario(
            "reach_but_never_stop_500_cap",
            3,
            START,
            GOAL_5M,
            reach + _hold("turn_left", 482, at_4p5),
            _line(19),
            expected={
                "distance_to_goal": 0.5,
                "success": 0.0,
                "spl": 0.0,
                "path_length": 4.5,
                "oracle_navigation_error": 0.5,
                "oracle_success": 1.0,
                "ndtw": 1.0,
                "sdtw": 0.0,
                "steps_taken": 500.0,
            },
        ),
        # Exactly on the radius: both success tests are strict.
        Scenario(
            "stop_at_exactly_3m",
            4,
            START,
            GOAL_5M,
            _forward_steps(8) + _stop((2.0, 0.0, 0.0)),
            GT_TO_GOAL,
            expected={
                "distance_to_goal": 3.0,
                "success": 0.0,
                "oracle_success": 0.0,
                "oracle_navigation_error": 3.0,
                "spl": 0.0,
                "steps_taken": 9.0,
            },
        ),
        # A path parallel to its reference: every reference point pays the offset, so nDTW is
        # exp(-offset / success radius).
        Scenario(
            "ndtw_shifted_gt",
            5,
            (0.0, 0.0, SHIFT),
            (100.0, 0.0, 0.0),
            [("move_forward", (1.0, 0.0, SHIFT)), ("move_forward", (2.0, 0.0, SHIFT))],
            GT_TINY,
            expected={"ndtw": math.exp(-SHIFT / 3.0), "path_length": 2.0, "steps_taken": 2.0},
        ),
        # No navmesh path: infinite distances, no success, the path measures stay finite.
        Scenario(
            "unreachable_goal",
            "text_id_6",
            START,
            GOAL_5M,
            _forward_steps(3) + _stop((0.75, 0.0, 0.0)),
            GT_TO_GOAL,
            reachable=False,
            expected={
                "distance_to_goal": math.inf,
                "success": 0.0,
                "oracle_success": 0.0,
                "oracle_navigation_error": math.inf,
                "path_length": 0.75,
                "steps_taken": 4.0,
                "sdtw": 0.0,
            },
        ),
    ]


SCENARIOS = scenarios()
SCENARIO_IDS = [scenario.name for scenario in SCENARIOS]


# ----------------------------------------------------------------------------- fakes


class FakeSim:
    """Scripted agent position (float32 like habitat-sim) and straight-line geodesics."""

    def __init__(self, start: Point, goal: Point, reachable: bool = True) -> None:
        self.position = np.asarray(start, dtype=np.float32)
        self.goal = np.asarray(goal, dtype=np.float64)
        self.reachable = reachable

    def get_agent_state(self) -> SimpleNamespace:
        return SimpleNamespace(position=self.position.copy())

    def geodesic_distance(self, position_a: Any, position_b: Any, episode: Any = None) -> float:
        if not self.reachable:
            return math.inf
        goals = np.asarray(position_b, dtype=np.float64).reshape(-1, 3)
        start = np.asarray(position_a, dtype=np.float64)
        return float(np.min(np.linalg.norm(goals - start, axis=1)))


class FakeTask:
    def __init__(self) -> None:
        self.measurements: Measurements = None  # type: ignore[assignment]
        self.is_stop_called = False


def write_gt(path: Path, entries: dict[str, list[list[float]]]) -> None:
    with gzip.open(path, "wt") as f:
        json.dump({key: {"locations": locations} for key, locations in entries.items()}, f)


def build_measurements(sim: FakeSim, task: FakeTask, ndtw_config: NDTWMeasurementConfig) -> None:
    """Instantiate the measures exactly as ``EmbodiedTask._init_entities`` does, in task order."""

    def make(cls: type, node: Any) -> Any:
        return cls(sim=sim, config=OmegaConf.structured(node), dataset=None, task=task)

    task.measurements = Measurements(
        [
            make(DistanceToGoal, DistanceToGoalMeasurementConfig()),
            make(Success, SuccessMeasurementConfig(success_distance=SUCCESS_DISTANCE)),
            make(SPL, SPLMeasurementConfig()),
            make(PathLength, PathLengthMeasurementConfig()),
            make(OracleNavigationError, OracleNavigationErrorMeasurementConfig()),
            make(OracleSuccess, OracleSuccessMeasurementConfig(success_distance=SUCCESS_DISTANCE)),
            make(NDTW, ndtw_config),
            make(SDTW, SDTWMeasurementConfig()),
            make(StepsTaken, StepsTakenMeasurementConfig()),
        ]
    )


def make_episode(scenario: Scenario) -> NavigationEpisode:
    return NavigationEpisode(
        episode_id=scenario.episode_id,
        scene_id="fake/scene.glb",
        start_position=list(scenario.start),
        start_rotation=[0.0, 0.0, 0.0, 1.0],
        goals=[NavigationGoal(position=list(scenario.goal))],
    )


def run_scenario(scenario: Scenario, gt_path: str) -> tuple[dict[str, float], FakeTask]:
    """Drive the measures through reset and one update per action; return the final metrics."""
    sim = FakeSim(scenario.start, scenario.goal, scenario.reachable)
    task = FakeTask()
    build_measurements(
        sim,
        task,
        NDTWMeasurementConfig(split=SPLIT, gt_path=gt_path, success_distance=SUCCESS_DISTANCE),
    )
    episode = make_episode(scenario)
    task.measurements.reset_measures(episode=episode, task=task, observations={})
    for action, position in scenario.steps:
        # habitat runs the action first (StopAction sets the flag, moves change the position)
        # and updates the measures afterwards.
        if action == "stop":
            task.is_stop_called = True
        sim.position = np.asarray(position, dtype=np.float32)
        task.measurements.update_measures(
            episode=episode, action={"action": action}, task=task, observations={}
        )
    metrics = {key: float(value) for key, value in task.measurements.get_metrics().items()}
    return metrics, task


def exact_dtw(path: Sequence[Sequence[float]], reference: Sequence[Sequence[float]]) -> float:
    """Exact O(N M) dynamic time warping with Euclidean point costs (what fastdtw approximates)."""
    a = np.asarray(path, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    cost = np.full((len(a) + 1, len(b) + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d = float(np.linalg.norm(a[i - 1] - b[j - 1]))
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(cost[len(a), len(b)])


def dedup(points: Sequence[Sequence[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for point in points:
        point = [float(v) for v in np.asarray(point, dtype=np.float32).tolist()]
        if not out or point != out[-1]:
            out.append(point)
    return out


@pytest.fixture(scope="module")
def gt_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A ``{split}_gt.json.gz`` keyed by string ids, as the official ground-truth files are."""
    root = tmp_path_factory.mktemp("gt")
    write_gt(
        root / f"{SPLIT}_gt.json.gz",
        {str(scenario.episode_id): scenario.gt_locations for scenario in SCENARIOS},
    )
    return str(root / "{split}_gt.json.gz")


# ----------------------------------------------------------------------------- tests


@pytest.mark.parametrize("scenario", SCENARIOS, ids=SCENARIO_IDS)
def test_hand_computed_expectations(scenario: Scenario, gt_path: str) -> None:
    metrics, task = run_scenario(scenario, gt_path)
    assert list(metrics) == MEASURE_UUIDS
    for key, expected in scenario.expected.items():
        if math.isinf(expected):
            assert math.isinf(metrics[key]) and metrics[key] > 0, key
        else:
            assert metrics[key] == pytest.approx(expected, abs=1e-9), key
    # nDTW runs fastdtw over the path with consecutive duplicates dropped (turning in place adds
    # no location); on paths this short it must agree with the exact warping cost.
    path = dedup(scenario.positions)
    assert task.measurements.measures["ndtw"].locations == path
    exact = math.exp(
        -exact_dtw(path, scenario.gt_locations) / (len(scenario.gt_locations) * SUCCESS_DISTANCE)
    )
    assert metrics["ndtw"] == pytest.approx(exact, abs=1e-9)
    assert metrics["sdtw"] == pytest.approx(metrics["success"] * metrics["ndtw"], abs=1e-12)


def test_unreachable_goal_official_values_and_the_env_rule(gt_path: str) -> None:
    scenario = next(s for s in SCENARIOS if s.name == "unreachable_goal")
    metrics, _ = run_scenario(scenario, gt_path)
    assert math.isnan(metrics["spl"]), "habitat's SPL is 0 * inf / inf on an unreachable goal"
    assert 0.0 < metrics["ndtw"] <= 1.0
    ready = apply_unreachable_rule(metrics)
    assert ready["ne_unreachable"] is True and ready["spl"] == 0.0
    assert math.isinf(ready["distance_to_goal"])
    reachable = apply_unreachable_rule(run_scenario(SCENARIOS[0], gt_path)[0])
    assert reachable["ne_unreachable"] is False and reachable["spl"] == 1.0


def test_role_gt_files_are_merged_and_string_ids_resolve(tmp_path: Path) -> None:
    # Two forward steps end 0.5 m short of a 1 m goal: inside the radius, so success is 1.
    scenario = Scenario(
        "follower_role",
        "text_id_8",
        START,
        (1.0, 0.0, 0.0),
        _forward_steps(2) + _stop((0.5, 0.0, 0.0)),
        _line(3),
    )
    write_gt(tmp_path / f"{SPLIT}_guide_gt.json.gz", {"text_id_7": _line(2)})
    write_gt(tmp_path / f"{SPLIT}_follower_gt.json.gz", {"text_id_8": scenario.gt_locations})
    metrics, task = run_scenario(scenario, str(tmp_path / "{split}_{role}_gt.json.gz"))
    assert set(task.measurements.measures["ndtw"].gt_json) == {"text_id_7", "text_id_8"}
    assert metrics["ndtw"] == pytest.approx(1.0) and metrics["success"] == 1.0


def test_measure_configs_register_with_official_defaults_and_refuse_exact_dtw(
    gt_path: str,
) -> None:
    register_measurement_configs()
    register_measurement_configs()
    repo = ConfigStore.instance().repo["habitat"]["task"]["measurements"]
    for name, node in MEASUREMENT_CONFIGS.items():
        entry = repo[f"{name}.yaml"]
        assert entry.package == f"habitat.task.measurements.{name}"
        assert OmegaConf.to_container(entry.node)["type"] == node().type
    defaults = OmegaConf.to_container(OmegaConf.structured(NDTWMeasurementConfig()))
    assert defaults["fdtw"] is True and defaults["success_distance"] == 3.0
    oracle_defaults = OmegaConf.to_container(OmegaConf.structured(OracleSuccessMeasurementConfig()))
    assert oracle_defaults["success_distance"] == 3.0
    # The exact ``dtw`` package is refused rather than approximated: nDTW is fastdtw only.
    with pytest.raises(NotImplementedError):
        build_measurements(
            FakeSim(START, GOAL_5M),
            FakeTask(),
            NDTWMeasurementConfig(split=SPLIT, gt_path=gt_path, fdtw=False),
        )
