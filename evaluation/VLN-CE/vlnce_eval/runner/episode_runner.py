# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Roll out the policy's predictions in an episode and write the episode's result files.

History contains copied reset/post-action RGB frames. The policy receives up to eight frames
spread evenly over the episode's steps and the unchanged instruction. An executor carries out each
prediction: the official discrete agent takes at most four actions, a walking body follows the
same segments. Empty motion stops immediately (STOP). A geodesic distance that keeps repeating
ends the episode without STOP, so an episode ended by this no-progress rule is never a success.
A disconnected start is still rolled out.
"""

from __future__ import annotations

import json
import statistics
import struct
import time
import zlib
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vlnce_eval.policy.history import history_indices
from vlnce_eval.runner import extra_measures
from vlnce_eval.runner.adapter import STOP, BenchmarkExecutor
from vlnce_eval.runner.decision import NoProgressGuard
from vlnce_eval.runner.episode_folder import (
    DECISIONS_FILE,
    DONE_MARKER,
    FRAMES_DIR,
    METRICS_FILE,
    STEPS_FILE,
)


def rgb_frame(obs: Mapping[str, Any]) -> np.ndarray:
    """The ``(H, W, 3)`` uint8 RGB frame of an observation (a trailing alpha channel is dropped).

    Raises:
        ValueError: No ``rgb`` entry, wrong dtype or rank.
    """
    if "rgb" not in obs:
        raise ValueError("observation has no 'rgb' entry")
    frame = np.asarray(obs["rgb"])
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError(f"rgb must be (H, W, 3) uint8, got {frame.shape} {frame.dtype}")
    return np.ascontiguousarray(frame[:, :, :3])


def write_png(path: Path, rgb: np.ndarray) -> None:
    """Write an ``(H, W, 3)`` uint8 array as an 8-bit RGB PNG (stdlib only)."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) uint8, got {rgb.shape} {rgb.dtype}")
    height, width = rgb.shape[:2]
    raw = b"".join(b"\x00" + np.ascontiguousarray(row).tobytes() for row in rgb)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def jsonable(value: Any) -> Any:
    """Plain Python numbers / lists for numpy scalars and arrays (NaN and inf stay as they are)."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def is_finished(out_dir: Path) -> bool:
    """Whether ``out_dir`` holds a complete episode (its ``.done`` marker is written last)."""
    return (Path(out_dir) / DONE_MARKER).is_file()


def episode_dir(run_dir: Path, episode_id: str) -> Path:
    return Path(run_dir) / "episodes" / str(episode_id)


def step_frame_path(out_dir: Path, step_id: int) -> Path:
    """Where an episode directory keeps the saved frame of a step."""
    return Path(out_dir) / FRAMES_DIR / f"step_{step_id:04d}.png"


def start_step_frames(frames_dir: Path) -> None:
    """Make the folder of the saved frames, without the step frames of an earlier attempt."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    for stale in frames_dir.glob("step_*.png"):
        stale.unlink()


def select_episode_ids(
    all_ids: Sequence[str],
    requested: Sequence[str] | None = None,
    shard_index: int = 0,
    num_shards: int = 1,
    count: int | None = None,
) -> list[str]:
    """Episodes of one shard: the given order, filtered to ``requested``, thinned to ``count``
    evenly spaced ones, then ``[k::N]``.

    Raises:
        ValueError: Unknown requested ids, or a shard outside ``0 <= k < N``.
    """
    if not 0 <= shard_index < num_shards:
        raise ValueError(f"shard {shard_index}/{num_shards} is out of range")
    ids = [str(i) for i in all_ids]
    if requested is not None:
        wanted = {str(i) for i in requested}
        unknown = sorted(wanted - set(ids))
        if unknown:
            raise ValueError(f"unknown episode ids: {unknown}")
        ids = [i for i in ids if i in wanted]
    if count is not None and count < len(ids):
        ids = [ids[(2 * k + 1) * len(ids) // (2 * count)] for k in range(count)]
    return ids[shard_index::num_shards]


def infer_time_stats(infer_s: Sequence[float]) -> dict[str, float | int]:
    """Count, total, mean, median, min and max of the policy call times (zeros when empty)."""
    if not infer_s:
        return {"n": 0, "total": 0.0, "mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "n": len(infer_s),
        "total": float(sum(infer_s)),
        "mean": float(statistics.fmean(infer_s)),
        "median": float(statistics.median(infer_s)),
        "min": float(min(infer_s)),
        "max": float(max(infer_s)),
    }


def pose_record(env, step_id: int, action: str | None, executor: Any) -> dict[str, Any]:
    """Record the reset or post-action pose and geodesic distance, then where the body and
    the camera are in the simulator's frame (``vlnce_eval.runner.step_poses``) and what the
    executor holds of its body.
    """
    # Imported here: only a rollout needs the rendering library. Reading a run directory, as the
    # aggregation does, takes this module's file names without it.
    from vlnce_eval.runner.step_poses import step_poses

    pose = env.agent_pose()
    return {
        "step_id": step_id,
        "action": action,
        "x": float(pose.x),
        "y": float(pose.y),
        "yaw": float(pose.yaw),
        "distance_to_goal": float(env.metrics()["distance_to_goal"]),
        **step_poses(env, float(pose.yaw)),
        **executor.body_record(),
    }


def _write_outputs(
    out_dir: Path,
    record: Mapping[str, Any],
    steps: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    done = out_dir / DONE_MARKER
    if done.exists():
        done.unlink()
    write_jsonl(out_dir / STEPS_FILE, steps)
    write_jsonl(out_dir / DECISIONS_FILE, decisions)
    (out_dir / METRICS_FILE).write_text(json.dumps(jsonable(record), indent=1))
    done.touch()


def run_episode(
    env,
    policy,
    episode_id: str,
    max_steps: int,
    out_dir: Path,
    dump_frames: int = 0,
    executor: Any = None,
    measures: Sequence[extra_measures.ExtraMeasure] = (),
    save_frames: bool = False,
) -> dict[str, Any]:
    """Execute predictions and write metrics, step/decision JSONL, then the done marker.

    Args:
        env: VLN-CE environment exposing reset, step, metrics, agent_pose, feet, camera_pose,
            scene_file, scene_path and instruction_text.
        policy: Client or oracle with infer(frames, frame_indices, instruction,
            episode_id, request_index) returning chunk, seed, timings and sequence_length.
        episode_id: Dataset episode to reset; also the policy's deterministic seed key.
        max_steps: Action cap, including STOP (200 for R2R, 300 for RxR).
        out_dir: Episode directory containing metrics.json, steps.jsonl and decisions.jsonl.
        dump_frames: Number of initial decisions whose policy inputs are written as PNGs.
        executor: The body that carries out a prediction (default: the official discrete agent).
        measures: Extra measures; their numbers are written to metrics.json as extra_measures.
            In out_dir a measure owns <name>.<suffix> and <name>/ (extra_measures.EpisodeInfo).
        save_frames: Write the frame of every step, the first included, as
            frames/step_<step_id>.png with the id in four digits.
    """
    executor = BenchmarkExecutor() if executor is None else executor
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    out_dir = Path(out_dir)
    episode_id = str(episode_id)
    started = time.perf_counter()
    observation = env.reset(episode_id)
    # A body with its own camera supplies the first view; otherwise it is the reset observation.
    observation = executor.start(env) or observation
    started_id = str(env.metrics()["episode_id"])
    if started_id != episode_id:
        raise ValueError(f"env.reset({episode_id!r}) started episode {started_id!r}")
    instruction = env.instruction_text
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("episode instruction is empty")
    # Simulator observations may share storage across renders.
    history = [rgb_frame(observation).copy()]
    steps = [pose_record(env, 0, None, executor)]
    if save_frames:
        start_step_frames(out_dir / FRAMES_DIR)
        write_png(step_frame_path(out_dir, 0), history[0])
    episode = extra_measures.EpisodeInfo(episode_id, Path(env.scene_path), out_dir)
    extra_measures.start(measures, executor, steps[0], episode)
    decisions = []
    infer_times = []
    step_id = 0
    guard = NoProgressGuard()
    initially_unreachable = bool(env.metrics()["ne_unreachable"])
    stop_reason = "fall" if executor.fallen else "max_steps"
    while stop_reason != "fall" and not env.episode_over and step_id < max_steps:
        selected = history_indices(step_id)
        frames = [history[index] for index in selected]
        infer_start = time.perf_counter()
        response = policy.infer(
            np.stack(frames),
            frame_indices=selected,
            instruction=instruction,
            episode_id=episode_id,
            request_index=len(decisions),
        )
        infer_times.append(time.perf_counter() - infer_start)
        actions = executor.moves(response.chunk)
        if not actions:
            actions = [STOP]
            stop_reason = "stop"
        elif guard.update(float(env.metrics()["distance_to_goal"])):
            # The rule reads the simulator's distance to the goal, which the policy does not
            # have. No STOP is issued, so the episode scores as a failure wherever the body is.
            actions = []
            stop_reason = "no_progress"
        request_index = len(decisions)
        if request_index < dump_frames:
            frames_dir = out_dir / FRAMES_DIR
            frames_dir.mkdir(parents=True, exist_ok=True)
            for slot, (frame, frame_index) in enumerate(zip(frames, selected)):
                write_png(frames_dir / f"d{request_index:03d}_h{slot}_step{frame_index}.png", frame)
        decisions.append(
            {
                "request_index": request_index,
                "step_id": step_id,
                "frame_indices": selected,
                "chunk": np.asarray(response.chunk).tolist(),
                "actions": actions,
                "no_progress_count": guard.count,
                "seed": response.seed,
                "timings": response.timings,
                "sequence_length": response.sequence_length,
                "infer_s": infer_times[-1],
            }
        )
        if not actions:
            break
        if actions == [STOP]:
            executed = [(STOP, env.step(STOP))]
        else:
            executed = executor.execute(env, actions, max_steps - step_id)
        for action, observation in executed:
            step_id += 1
            history.append(rgb_frame(observation).copy())
            steps.append(pose_record(env, step_id, action, executor))
            if save_frames:
                write_png(step_frame_path(out_dir, step_id), history[-1])
            extra_measures.step(measures, steps[-1])
        if actions != [STOP]:
            decisions[-1].update(executor.report())
            if executor.fallen:
                # No STOP is issued, so the episode scores as a failure wherever the body lies.
                stop_reason = "fall"
                break
    metrics = dict(env.metrics())
    metrics.update(
        stop_reason=stop_reason,
        initially_unreachable=initially_unreachable,
        n_actions=step_id,
        n_decisions=len(decisions),
        n_still_chunks=sum(row["actions"] == [STOP] for row in decisions),
        infer_s=infer_time_stats(infer_times),
        wall_s=time.perf_counter() - started,
        instruction=instruction,
        scene_file=env.scene_file,
    )
    if measures:
        metrics["extra_measures"] = extra_measures.results(measures)
        from vlnce_eval.runner.extra_measures.body_collision import update_metrics

        update_metrics(metrics, measures)
    _write_outputs(out_dir, metrics, steps, decisions)
    return jsonable(metrics)
