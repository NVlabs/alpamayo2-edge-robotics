# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Turn a finished run directory into pose episodes of the rendering library.

Usage::

    python -m vlnce_eval.runner.export_poses RUN_DIR OUT_DIR

Every finished episode of the run becomes one pose episode (``a2e_robotics_rendering``, see
the README of that library): a row per recorded step with the body's ground point and level
heading, the camera pose the frame of the step was rendered from and, for a walking body, the
pose of the link that carries the camera. The episode fields come from the run's files: the
instruction is ``goal_value``, ``scene`` is the scene file as a path below the scene folder
(``scene_datasets`` of the data root), and ``camera`` is the name of the run's camera.
``goal_source`` is empty, because ``goal_value`` holds the text of the instruction.
``subset`` is empty as well. The episodes are written as JSON lines into ``OUT_DIR/jsonl``
and, when pyarrow is installed, as parquet into ``OUT_DIR/parquet``.

``python -m a2e_robotics_rendering render`` renders the frames of these episodes again from the
scene files. The episodes have no ``waypoints`` column. The steps of the discrete agent are
one action apart, so the waypoints of a row follow from the poses of the rows after it
(``a2e_robotics_rendering.labels``); the steps of a walking body are not. A row is flagged
``stop`` when it was recorded after the STOP action; an episode that ended without it (at the
step cap, by the no-progress rule or with a fall) has no such row, and waypoints made from
its poses end at its last row as if the policy had stopped there.

The exit status is 0 when every finished episode was written, and 1 when the run directory
holds no finished episode, was made before step rows held poses, or the output folders already
hold episodes; nothing is written then.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from a2e_robotics_rendering.poses import FolderWriter, PoseEpisode, PoseFormatError

from vlnce_eval.runner.adapter import STOP
from vlnce_eval.runner.aggregate import PROTOCOL_FILE
from vlnce_eval.runner.episode_runner import METRICS_FILE, STEPS_FILE, is_finished
from vlnce_eval.runner.step_poses import LINK_FIELDS, POSE_FIELDS


class ExportError(ValueError):
    """A run directory cannot be turned into pose episodes."""


def read_protocol(run_dir: Path) -> dict[str, Any]:
    """The ``protocol.json`` of a run whose step rows hold poses.

    Raises:
        ExportError: The file is missing, or records no camera, as a run made before step
            rows held poses does.
    """
    path = Path(run_dir) / PROTOCOL_FILE
    try:
        protocol = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ExportError(f"{path} cannot be read: {error}") from error
    camera = protocol.get("camera") if isinstance(protocol, dict) else None
    if not isinstance(camera, dict) or "name" not in camera:
        raise ExportError(f"{path} records no camera: the run was made before step rows held poses")
    return protocol


def read_episode(directory: Path, camera: str) -> PoseEpisode:
    """The pose episode of one finished episode directory.

    Args:
        directory: ``episodes/<id>`` of a run directory.
        camera: Name of the run's camera.

    Raises:
        ExportError: The files of the episode hold no poses or do not make a valid episode.
    """
    try:
        metrics = json.loads((directory / METRICS_FILE).read_text())
        steps = [json.loads(line) for line in (directory / STEPS_FILE).read_text().splitlines()]
    except (OSError, ValueError) as error:
        raise ExportError(f"{directory} cannot be read: {error}") from error
    missing = [name for name in POSE_FIELDS if not steps or name not in steps[0]]
    if missing or "scene_file" not in metrics:
        raise ExportError(
            f"{directory} holds no poses: the run was made before step rows held them"
        )
    names = [*POSE_FIELDS, *(name for name in LINK_FIELDS if name in steps[0])]
    try:
        return PoseEpisode(
            episode_id=str(metrics["episode_id"]),
            scene=metrics["scene_file"],
            camera=camera,
            goal_value=metrics["instruction"],
            frame_index=[row["step_id"] for row in steps],
            stop=[row["action"] == STOP for row in steps],
            **{name: [row[name] for row in steps] for name in names},
        )
    except (KeyError, PoseFormatError) as error:
        raise ExportError(f"{directory} does not make a pose episode: {error}") from error


def finished_episodes(run_dir: Path) -> tuple[list[Path], int]:
    """The directories of the finished episodes of a run, in the order of their names, and the
    number of episodes that did not finish.

    Raises:
        ExportError: The run directory holds no finished episode.
    """
    directories = sorted(path for path in (Path(run_dir) / "episodes").glob("*") if path.is_dir())
    finished = [path for path in directories if is_finished(path)]
    if not finished:
        raise ExportError(f"{run_dir} holds no finished episode")
    return finished, len(directories) - len(finished)


def export_run(run_dir: Path, out_dir: Path) -> tuple[list[PoseEpisode], list[str], int]:
    """Write the finished episodes of a run directory as pose episodes.

    Nothing is written unless every finished episode makes a valid pose episode.

    Args:
        run_dir: A run directory of the evaluation.
        out_dir: Where the folders go: ``jsonl`` and, with pyarrow, ``parquet``.

    Returns:
        The episodes in the order they were written, which is the order of their ids as text,
        the forms they were written in, and the number of episodes that were left out because
        they did not finish.

    Raises:
        ExportError: No finished episode, a run without poses, an episode that does not make
            a valid pose episode, or an output folder that already holds episodes.
    """
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    camera = str(read_protocol(run_dir)["camera"]["name"])
    finished, unfinished = finished_episodes(run_dir)
    episodes = [read_episode(path, camera) for path in finished]
    forms = ["jsonl", "parquet"] if importlib.util.find_spec("pyarrow") else ["jsonl"]
    try:
        writers = [FolderWriter(out_dir / form, form) for form in forms]
    except FileExistsError as error:
        raise ExportError(str(error)) from error
    for writer in writers:
        with writer:
            for episode in episodes:
                writer.write(episode)
    return episodes, forms, unfinished


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="a run directory of the evaluation")
    parser.add_argument("out_dir", type=Path, help="where the pose episodes are written")
    args = parser.parse_args(argv)
    try:
        episodes, forms, unfinished = export_run(args.run_dir, args.out_dir)
    except ExportError as error:
        print(f"[export_poses] {error}", file=sys.stderr)
        return 1
    folders = " and ".join(str(args.out_dir / form) for form in forms)
    rows = sum(episode.length for episode in episodes)
    print(
        f"[export_poses] {len(episodes)} episodes, {rows} rows, camera {episodes[0].camera}: "
        f"{folders}"
    )
    if "parquet" not in forms:
        print("[export_poses] pyarrow is not installed: no parquet folder was written")
    if unfinished:
        print(f"[export_poses] {unfinished} episodes did not finish and were left out")
    scenes_dir = read_protocol(args.run_dir).get("habitat", {}).get("dataset", {}).get("scenes_dir")
    print(f"[export_poses] scene folder of the run: {scenes_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
