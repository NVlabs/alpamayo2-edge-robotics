# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read one episode of a finished run directory, to look at it outside the simulator.

A run directory is what ``scripts/launch_eval.sh`` leaves. These functions need numpy and the
standard library, and pillow for a saved frame, so they run under the simulator interpreter
and under the model interpreter alike.

Positions are in the planar frame of the evaluation: ``x`` is the simulator's x, ``y`` is minus
its z, and a heading ``yaw`` is in radians, counter-clockwise seen from above. The waypoints
of a prediction are rows of ``[forward_m, left_m, yaw_rad]`` in the frame of the step the
prediction was made at: x forward, y left, yaw positive to the left.
"""

from __future__ import annotations

import gzip
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from vlnce_eval.runner.aggregate import ERROR_FILE
from vlnce_eval.runner.episode_runner import (
    DECISIONS_FILE,
    METRICS_FILE,
    STEPS_FILE,
    episode_dir,
    is_finished,
    step_frame_path,
)


class RunReadError(ValueError):
    """A run directory does not hold what was asked of it."""


@dataclass(frozen=True)
class EpisodeRecord:
    """What a run recorded of one finished episode.

    Attributes:
        directory: ``episodes/<id>`` of the run directory.
        metrics: ``metrics.json``: the measures, the instruction and the scene file.
        steps: The rows of ``steps.jsonl``: the start of the episode, then one row per
            executed step.
        decisions: The rows of ``decisions.jsonl``: one per prediction, with the step it was
            made at (``step_id``), the steps whose frames the policy was given
            (``frame_indices``), the waypoints (``chunk``), the seed and the actions. The
            actions are empty for the prediction at which the no-progress rule ended the
            episode: no step follows that prediction.
        poses: Planar ``[x_m, y_m, yaw_rad]`` of every row of ``steps``, float64 of shape
            (N, 3).
    """

    directory: Path
    metrics: dict[str, Any]
    steps: list[dict[str, Any]]
    decisions: list[dict[str, Any]]
    poses: np.ndarray


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_episode(run_dir: str | Path, episode_id: str | int) -> EpisodeRecord:
    """Read the files of one finished episode of a run directory.

    Raises:
        RunReadError: The episode failed, did not finish or is not part of the run.
    """
    directory = episode_dir(Path(run_dir), str(episode_id))
    if not is_finished(directory):
        error = directory / ERROR_FILE
        if error.is_file():
            reason = json.loads(error.read_text()).get("error")
            raise RunReadError(f"Episode {episode_id} of {run_dir} failed: {reason}")
        finished = sorted(
            path.name for path in (Path(run_dir) / "episodes").glob("*") if is_finished(path)
        )
        raise RunReadError(
            f"{run_dir} holds no finished episode {episode_id}; its finished episodes are: "
            f"{', '.join(finished) or 'none'}"
        )
    steps = _rows(directory / STEPS_FILE)
    return EpisodeRecord(
        directory=directory,
        metrics=json.loads((directory / METRICS_FILE).read_text()),
        steps=steps,
        decisions=_rows(directory / DECISIONS_FILE),
        poses=np.array([[row["x"], row["y"], row["yaw"]] for row in steps], dtype=np.float64),
    )


def waypoints_in_world(pose: ArrayLike, waypoints: ArrayLike) -> np.ndarray:
    """Planar poses of waypoints that are given in the frame of a planar pose.

    Args:
        pose: ``[x_m, y_m, yaw_rad]`` of the step the waypoints were predicted at.
        waypoints: Rows of ``[forward_m, left_m, yaw_rad]`` in the frame of that pose, shape
            (N, 3).

    Returns:
        Rows of ``[x_m, y_m, yaw_rad]`` in the planar frame, float64 of shape (N, 3).

    Raises:
        ValueError: The waypoints are not rows of three values.
    """
    x, y, yaw = np.asarray(pose, dtype=np.float64)
    waypoints = np.asarray(waypoints, dtype=np.float64)
    if waypoints.ndim != 2 or waypoints.shape[1] != 3:
        raise ValueError(f"Waypoints are rows of [forward_m, left_m, yaw_rad]: {waypoints.shape}")
    cos, sin = math.cos(yaw), math.sin(yaw)
    forward, left = waypoints[:, 0], waypoints[:, 1]
    return np.column_stack(
        [x + cos * forward - sin * left, y + sin * forward + cos * left, yaw + waypoints[:, 2]]
    )


def read_step_frame(directory: str | Path, step_id: int) -> np.ndarray:
    """The frame of a step that a run made with ``--save-frames`` wrote.

    The file holds the frame without loss, so the result is the array the policy was given.

    Args:
        directory: ``episodes/<id>`` of the run directory.
        step_id: The step, 0 for the start of the episode.

    Returns:
        The RGB frame, uint8 of shape (H, W, 3).

    Raises:
        RunReadError: The episode has no saved frame of that step.
    """
    # Imported here: the rest of this module works without pillow.
    from PIL import Image

    path = step_frame_path(Path(directory), step_id)
    if not path.is_file():
        raise RunReadError(f"{path} is missing: make the run with --save-frames")
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def goal_position(protocol: Mapping[str, Any], episode_id: str | int) -> np.ndarray:
    """Where the goal of an episode is, read from the episode file of the dataset.

    A run records the distance to the goal of every step and not the goal itself. Its
    ``protocol.json`` names the episode file it read, and this function reads the goal there.

    Args:
        protocol: The ``protocol.json`` of the run.
        episode_id: The episode.

    Returns:
        Planar ``[x_m, y_m]`` of the goal, float64 of shape (2,).

    Raises:
        RunReadError: The episode file is not where the run read it, or lacks the episode.
    """
    dataset = protocol["habitat"]["dataset"]
    for role in dataset.get("roles") or [None]:
        path = Path(dataset["data_path"].format(split=dataset["split"], role=role))
        try:
            with gzip.open(path, "rt") as handle:
                episodes = json.load(handle)["episodes"]
        except OSError as error:
            raise RunReadError(f"The episode file of the run cannot be read: {error}") from error
        for episode in episodes:
            if str(episode["episode_id"]) == str(episode_id):
                x, _, z = episode["goals"][0]["position"]
                return np.array([x, -z], dtype=np.float64)
    raise RunReadError(f"The episode files of the run hold no episode {episode_id}")
