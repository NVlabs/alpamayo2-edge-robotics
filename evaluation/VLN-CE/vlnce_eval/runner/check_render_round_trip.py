# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that the frames of a run can be rendered again from the poses it recorded.

Usage::

    python -m vlnce_eval.runner.check_render_round_trip RUN_DIR WORK_DIR [--gpu N]
        [--pose-source camera|mount]

``RUN_DIR`` is a run directory made with ``--save-frames``. The check

1. exports the poses of the run into ``WORK_DIR/poses`` (``vlnce_eval.runner.export_poses``)
   and writes the camera that ``protocol.json`` records as the camera file
   ``WORK_DIR/camera.yaml``;
2. renders the poses with the command of the rendering library, ``python -m
   a2e_robotics_rendering render``, with that camera and from the scene files of the run's
   data root, into ``WORK_DIR/rendered`` with the frames as PNG in ``WORK_DIR/frames``;
3. compares every rendered frame with the frame the run saved for that step.

For each episode it prints the number of frames, the largest difference in any pixel and
channel, the mean difference and the mean difference of the frame that differs most, all in
grey levels, and the share of pixels that differ by more than 1 grey level, over the episode
and in its worst frame; for an episode with frames above the bounds also how many frames.
Episodes that did not finish hold no complete record and are not compared; their number is
printed. ``--pose-source mount`` renders from the mount link pose (or body pose) of the rows
and the mount of the camera, instead of the camera pose the run read back from the simulator.

A frame is within the bounds when it differs from the saved one by at most 0.5 grey levels on
average and at most 1 % of its pixels differ by more than 1 grey level. The frames of
``benchmark`` mode come back identical. In ``g1`` mode the evaluation gives the simulator the
camera pose relative to the body and the renderer gives it directly, so the two views agree
only to single precision, and a few pixels on the edges of objects get another colour.

It needs what rendering needs: habitat-sim, a GPU and pillow. The render command runs in a
process of its own, because the simulator ends the process it is in when it cannot start. The
exit status is 0 when every frame is within the bounds, 1 when a frame is not, and 2 when the
check could not be made: the run holds no poses or no saved frames, ``WORK_DIR`` already holds
results of the check, or the render command failed or was ended. When the frames could not be
rendered, ``WORK_DIR`` is left without results, so the same folder can be given again.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml
from a2e_robotics_rendering.poses import PoseEpisode
from a2e_robotics_rendering.render import POSE_SOURCES

from vlnce_eval.runner.episode_runner import episode_dir, step_frame_path
from vlnce_eval.runner.export_poses import ExportError, export_run, finished_episodes, read_protocol

DIFFERENT = 1
"""Grey levels above which a pixel counts as different, in any of its channels."""
PIXEL_SHARE = 0.01
"""Share of the pixels of a re-rendered frame that may be different from the saved one."""
MEAN_DIFFERENCE = 0.5
"""Grey levels a re-rendered frame may differ from the saved one on average."""
BOUNDS = (
    f"at most {PIXEL_SHARE:.0%} of its pixels differ by more than {DIFFERENT} grey level, and "
    f"{MEAN_DIFFERENCE} grey levels on average"
)
"""The bounds in words, as the check prints them."""
RESULTS = ("poses", "camera.yaml", "rendered", "frames")
"""What the check writes into its work folder."""


class RoundTripError(RuntimeError):
    """The frames of a run could not be compared with re-rendered ones."""


class FrameDifference(NamedTuple):
    """How two uint8 frames of one shape differ.

    Attributes:
        largest: The largest difference in any pixel and channel, in grey levels.
        mean: The mean difference over every pixel and channel, in grey levels.
        share: The share of pixels that differ by more than ``DIFFERENT`` in a channel.
    """

    largest: int
    mean: float
    share: float


@dataclass(frozen=True)
class EpisodeDifference:
    """How the saved frames of an episode differ from the re-rendered ones.

    Attributes:
        largest: The largest difference in any pixel and channel of any frame, in grey levels.
        mean: The mean difference over all frames, in grey levels.
        worst_frame: The mean difference of the frame that differs most, in grey levels.
        share: The share of different pixels over all frames.
        worst_share: The share of different pixels in the frame that has most of them.
        frames_above: Frames that are not within the bounds.
    """

    largest: int
    mean: float
    worst_frame: float
    share: float
    worst_share: float
    frames_above: int


def frame_difference(first: np.ndarray, second: np.ndarray) -> FrameDifference:
    """The difference between two uint8 frames of one shape, of ``(H, W, 3)``."""
    difference = np.abs(first.astype(np.int16) - second.astype(np.int16))
    different = difference.max(axis=2) > DIFFERENT
    return FrameDifference(int(difference.max()), float(difference.mean()), float(different.mean()))


def within_bounds(difference: FrameDifference) -> bool:
    """Whether two frames show the same view: they may differ in a few pixels on edges."""
    return difference.share <= PIXEL_SHARE and difference.mean <= MEAN_DIFFERENCE


def rendering_command(arguments: list[str]) -> int:
    """Run ``python -m a2e_robotics_rendering`` with these arguments in a process of its own.

    Returns:
        The exit status of that process; the negative number of the signal that ended it.
    """
    command = [sys.executable, "-m", "a2e_robotics_rendering", *arguments]
    return subprocess.run(command, check=False).returncode


def _read_png(path: Path) -> np.ndarray:
    from PIL import Image

    if not path.is_file():
        raise RoundTripError(f"{path} is missing")
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def compare_episode(episode: PoseEpisode, saved_dir: Path, rendered_dir: Path) -> EpisodeDifference:
    """Compare the saved frames of an episode with the re-rendered ones.

    Args:
        episode: The exported episode; its ``frame_index`` holds the step of every row.
        saved_dir: The episode's directory in the run: ``frames/step_<step>.png``.
        rendered_dir: The episode's folder of re-rendered frames: ``frame_<step>.png``.

    Raises:
        RoundTripError: A frame is missing, or the two frames of a step differ in size.
    """
    found = []
    for step in episode.frame_index.tolist():
        saved = _read_png(step_frame_path(saved_dir, step))
        rendered = _read_png(rendered_dir / f"frame_{step:04d}.png")
        if saved.shape != rendered.shape:
            raise RoundTripError(
                f"step {step} of episode {episode.episode_id} was saved as {saved.shape} and "
                f"rendered as {rendered.shape}"
            )
        found.append(frame_difference(saved, rendered))
    means, shares = [frame.mean for frame in found], [frame.share for frame in found]
    return EpisodeDifference(
        largest=max(frame.largest for frame in found),
        mean=float(np.mean(means)),
        worst_frame=max(means),
        share=float(np.mean(shares)),
        worst_share=max(shares),
        frames_above=sum(not within_bounds(frame) for frame in found),
    )


def check_run(run_dir: Path, work_dir: Path, gpu: int = 0, pose_source: str = "camera") -> bool:
    """Export, render and compare, printing one line per episode.

    Returns:
        Whether every frame of every episode is within the bounds.

    Raises:
        RoundTripError: The check could not be made, see the module docstring.
    """
    run_dir, work_dir = Path(run_dir), Path(work_dir)
    results = [work_dir / name for name in RESULTS]
    earlier = [path.name for path in results if path.exists()]
    if earlier:
        raise RoundTripError(
            f"{work_dir} already holds {', '.join(earlier)} of an earlier check: remove them or "
            "give another folder"
        )
    try:
        protocol = read_protocol(run_dir)
        scenes_dir = protocol["habitat"]["dataset"]["scenes_dir"]
        directories, unfinished = finished_episodes(run_dir)
        # Looked at before anything is written, so that this stop leaves the work folder as
        # it was.
        missing = [path.name for path in directories if not step_frame_path(path, 0).is_file()]
        if missing:
            raise RoundTripError(
                f"{len(missing)} of {len(directories)} episodes have no saved frames, the first "
                f"is episode {missing[0]}: make the run with --save-frames"
            )
        episodes, _, _ = export_run(run_dir, work_dir / "poses")
    except (ExportError, KeyError) as error:
        raise RoundTripError(f"the poses of {run_dir} cannot be exported: {error}") from error
    # The camera the run rendered with, not the shipped camera of its name: the two differ
    # for a run whose camera file was changed.
    camera_file = work_dir / "camera.yaml"
    camera_file.write_text(yaml.safe_dump(protocol["camera"]))
    frames_dir = work_dir / "frames"
    command = ["render", "--episodes", str(work_dir / "poses" / "jsonl")]
    command += ["--scenes", str(scenes_dir), "--out", str(work_dir / "rendered")]
    command += ["--camera", str(camera_file), "--frames-dir", str(frames_dir)]
    command += ["--gpu", str(gpu), "--pose-source", pose_source]
    print(f"[round_trip] python -m a2e_robotics_rendering {' '.join(command)}", flush=True)
    status = rendering_command(command)
    if status != 0:
        # Everything in the work folder was written by this call: it held none of it before.
        for path in results:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        ended = f"ended with status {status}" if status > 0 else f"was ended by signal {-status}"
        raise RoundTripError(f"the render command {ended}")
    passed = True
    for episode in episodes:
        found = compare_episode(
            episode, episode_dir(run_dir, episode.episode_id), frames_dir / episode.episode_id
        )
        line = (
            f"[round_trip] episode {episode.episode_id}: {episode.length} frames, largest "
            f"difference {found.largest}, mean {found.mean:.4f}, worst frame "
            f"{found.worst_frame:.4f}, different pixels {found.share:.4%}, worst frame "
            f"{found.worst_share:.4%}"
        )
        if found.frames_above:
            passed = False
            line += f"; ABOVE THE BOUNDS in {found.frames_above} frames"
        print(line, flush=True)
    if unfinished:
        print(
            f"[round_trip] {unfinished} episodes did not finish and were not compared", flush=True
        )
    return passed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="a run directory made with --save-frames")
    parser.add_argument("work_dir", type=Path, help="folder for the poses and the new frames")
    parser.add_argument("--gpu", type=int, default=0, help="index of the GPU that renders")
    parser.add_argument(
        "--pose-source",
        choices=POSE_SOURCES,
        default="camera",
        help="camera: render the camera pose each step recorded (default); mount: apply the "
        "mount of the camera to the recorded mount link pose or body pose",
    )
    args = parser.parse_args(argv)
    try:
        passed = check_run(args.run_dir, args.work_dir, args.gpu, args.pose_source)
    except (RoundTripError, ImportError) as error:
        print(f"[round_trip] {error}", file=sys.stderr)
        return 2
    if not passed:
        print(f"[round_trip] FAILED: a frame is the saved one when {BOUNDS}", file=sys.stderr)
        return 1
    print(f"[round_trip] every frame is the frame the run saved: {BOUNDS}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("MAGNUM_LOG", "quiet")
    os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
    sys.exit(main())
