# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one resumable shard of the VLN-CE evaluation.

Use --task r2r or rxr and --policy model or oracle. The history selection, the segment
walker, STOP rules and action caps are fixed. Each episode writes metrics.json, steps.jsonl,
decisions.jsonl and a .done marker, which the aggregate command reads.
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import functools
import hashlib
import json
import os
import sys
import traceback
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from vlnce_eval.policy.client import PolicyServerUnavailable
from vlnce_eval.policy.waypoints import WaypointClient, contract_info
from vlnce_eval.runner import extra_measures
from vlnce_eval.runner.adapter import MAX_ACTIONS, SEGMENT_X_M, SEGMENT_YAW_RAD
from vlnce_eval.runner.decision import (
    EXPECTED_EPISODES,
    NO_PROGRESS_COUNT_GT,
    NO_PROGRESS_EPSILON_M,
    STEP_CAPS,
)
from vlnce_eval.runner.episode_folder import ERROR_FILE
from vlnce_eval.runner.episode_runner import (
    episode_dir,
    is_finished,
    run_episode,
    select_episode_ids,
)
from vlnce_eval.runner.oracle import ORACLE_HORIZON, ShortestPathOracle

POLICIES = ("model", "oracle")
MODES = ("benchmark", "g1")
PLANNER_WEIGHT = "planner_sonic.onnx"
TRACKER_WEIGHTS = ("model_encoder.onnx", "model_decoder.onnx")
"""File names of the SONIC weights: G1 mode plans its gait and, with physics, also tracks it."""
SONIC_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "sonic"
G1_MODEL = SONIC_ROOT / "gear_sonic_deploy" / "g1" / "g1_29dof.xml"
"""The G1 MuJoCo model in the SONIC source, ``third_party/sonic``."""
G1_CAMERA = Path(__file__).resolve().parents[1] / "configs" / "cameras" / "g1_d455.yaml"
"""The camera the G1 carries and where it is mounted."""
PROTOCOL_FILE = "protocol.json"
SHARD_ERROR_FILE = "shard-{shard}.error.json"
SERVER_INFO_FILE = "server_info_shard{shard}_attempt{attempt}.json"
PROTOCOL_FREE_KEYS = ("server_url", "created_utc")
EXIT_SHARD_ABORTED = 4
MAX_CONSECUTIVE_FAILURES = 3
SERVER_RECOVERY_WAIT_S = 60.0
SERVER_RECOVERY_POLL_S = 5.0


def parse_shard(text: str) -> tuple[int, int]:
    """Parse k/N with 0 <= k < N."""
    try:
        k_text, n_text = text.split("/")
        k, n = int(k_text), int(n_text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--shard must look like k/N, got {text!r}") from None
    if not 0 <= k < n:
        raise argparse.ArgumentTypeError(f"--shard {text!r}: need 0 <= k < N")
    return k, n


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", choices=sorted(STEP_CAPS), required=True)
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--policy", choices=POLICIES, default="model")
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="benchmark",
        help="benchmark: the official discrete agent; g1: a G1 walking with the SONIC gait",
    )
    parser.add_argument(
        "--physics",
        action="store_true",
        help="with --mode g1: simulate the robot in MuJoCo, the SONIC controller tracking the "
        "gait (default: the robot follows the gait kinematically)",
    )
    parser.add_argument(
        "--scene-collision",
        action="store_true",
        help="with --mode g1 --physics: build static scene boxes and use native contacts",
    )
    parser.add_argument(
        "--sonic-weights",
        type=Path,
        default=os.environ.get("VLNCE_SONIC_WEIGHTS"),
        help="directory of the SONIC weights, needed by --mode g1 (default: $VLNCE_SONIC_WEIGHTS)",
    )
    parser.add_argument("--server-url", help="policy server URL (model policy)")
    parser.add_argument("--episodes", help='space-separated episode ids, e.g. "10 129"')
    parser.add_argument(
        "--episodes-file",
        type=Path,
        help="a file with the episode ids, separated by white space or line breaks, in place "
        "of --episodes",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        help="evaluate this many episodes spread evenly over the split (default: all of it)",
    )
    parser.add_argument("--shard", type=parse_shard, default=(0, 1), help="k/N")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=os.environ.get("VLNCE_DATA_ROOT"),
        help="directory holding datasets/ and scene_datasets/ (default: $VLNCE_DATA_ROOT)",
    )
    parser.add_argument("--dump-frames", type=int, default=0)
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="write the frame of every step, the first included, into the episode's directory "
        "as frames/step_<4 digits>.png",
    )
    parser.add_argument(
        "--measures",
        default="",
        help="extra measures to record, by name and separated by commas (default: none)",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args(argv)
    args.measures = [name for name in args.measures.split(",") if name]
    try:
        extra_measures.select(args.measures)
    except ValueError as error:
        parser.error(f"--measures: {error}")
    if args.data_root is None:
        parser.error("--data-root or VLNCE_DATA_ROOT is required")
    if args.physics and args.mode != "g1":
        parser.error("--physics applies only to --mode g1")
    if args.scene_collision and not args.physics:
        parser.error("--scene-collision requires --mode g1 --physics")
    if args.scene_collision and "body_collision" in args.measures:
        parser.error("--scene-collision cannot use body_collision; use --measures scene_blocked")
    if args.mode == "g1":
        missing = [
            name
            for name in sonic_weights(args.physics)
            if args.sonic_weights is None or not (args.sonic_weights / name).is_file()
        ]
        if missing:
            parser.error(
                "--mode g1 needs --sonic-weights or VLNCE_SONIC_WEIGHTS: a directory holding "
                f"{', '.join(missing)}"
            )
        if not G1_MODEL.is_file():
            parser.error(
                '--mode g1 needs the SONIC source in third_party/sonic (README.md, "Setup", '
                f"step 4): {G1_MODEL} is missing"
            )
    if args.policy == "model" and not args.server_url:
        parser.error("--server-url is required with --policy model")
    if args.policy == "oracle" and args.server_url:
        parser.error("--server-url applies only to --policy model")
    if args.attempt < 1:
        parser.error("--attempt counts from 1")
    if args.dump_frames < 0:
        parser.error("--dump-frames must be nonnegative")
    if args.episodes_file is not None:
        if args.episodes is not None or args.num_episodes is not None:
            parser.error("--episodes-file excludes --episodes and --num-episodes")
        try:
            # From here on the ids are what --episodes would have held.
            args.episodes = args.episodes_file.read_text(encoding="ascii")
        except (OSError, UnicodeDecodeError) as error:
            parser.error(f"--episodes-file: {error}")
    if args.num_episodes is not None and (args.num_episodes < 1 or args.episodes is not None):
        parser.error("--num-episodes is a positive count and excludes --episodes")
    if args.episodes is not None and not args.episodes.split():
        option = "--episodes" if args.episodes_file is None else "--episodes-file"
        parser.error(f"{option} must contain at least one episode id")
    return args


def sonic_weights(physics: bool) -> tuple[str, ...]:
    """The weight files G1 mode loads."""
    return (PLANNER_WEIGHT, *TRACKER_WEIGHTS) if physics else (PLANNER_WEIGHT,)


def ordered_episode_ids(env) -> list[str]:
    """Keep deterministic scene grouping across shards and resumes."""
    return sorted(env.episode_ids, key=lambda i: (str(env.episode(i).scene_id), str(i)))


def model_identity(info: Mapping[str, Any]) -> dict[str, Any]:
    """Bind model settings while keeping per-process startup timings only in server info."""
    return {
        "contract": info["contract"],
        "seed": info["seed"],
        "model": {
            key: value for key, value in info["model"].items() if key not in ("load_s", "warmup_s")
        },
    }


def protocol_record(
    args: argparse.Namespace,
    habitat_settings: Mapping[str, Any],
    model: Mapping[str, Any] | None = None,
    camera: Mapping[str, Any] | None = None,
    *,
    scene_paths: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Record every evaluation setting that must match before resuming a run directory.

    ``camera`` is the camera the frames are rendered with (``vlnce_eval.runner.step_poses``).
    """
    habitat_settings = dict(habitat_settings)
    habitat_settings.pop("gpu_device_id", None)
    if args.mode == "g1":
        # The simulator's entry holds where the sensor sits on the official agent, which is
        # not where a walking body carries its camera: ``camera`` says that.
        habitat_settings.pop("camera", None)
    measure_assets = {}
    if "body_collision" in args.measures:
        from vlnce_eval.runner.extra_measures.body_collision import BODY_MODEL

        measure_assets["body_collision_assets"] = {
            "xml": file_sha256(BODY_MODEL),
            "meshes": xml_mesh_sha256(BODY_MODEL),
        }
    runner_dir = Path(__file__).parent
    policy_dir = runner_dir.parent / "policy"
    runner_files = (
        "adapter.py",
        "decision.py",
        "episode_runner.py",
        "episode_folder.py",
        "oracle.py",
        "cli.py",
        "step_poses.py",
    )
    return {
        **measure_assets,
        "scene_assets_sha256": scene_assets_sha256(scene_paths),
        "task": args.task,
        "split": args.split,
        "mode": args.mode,
        "g1": g1_record(args) if args.mode == "g1" else None,
        "camera": dict(camera) if camera is not None else None,
        "policy": args.policy,
        "server_url": args.server_url,
        "data_root": str(args.data_root),
        "max_episode_steps": STEP_CAPS[args.task],
        "success_distance_m": 3.0,
        "forward_step_m": 0.25,
        "turn_angle_deg": 15,
        "max_actions": MAX_ACTIONS,
        "horizon": model["contract"]["horizon"] if model is not None else ORACLE_HORIZON,
        "action_indexed": True,
        "history": "whole_episode_uniform_stride_up_to_8_including_current",
        "instruction_transform": "none",
        "ndtw_algorithm": "fastdtw (as in the official VLN-CE evaluation)",
        "stop_rule": {"segment_x_m": SEGMENT_X_M, "segment_yaw_rad": SEGMENT_YAW_RAD},
        "no_progress": {
            "metric": "distance_to_goal",
            "epsilon_m": NO_PROGRESS_EPSILON_M,
            "count_gt": NO_PROGRESS_COUNT_GT,
        },
        "exec_policy": "cumulative segment walker; first four non-stationary actions",
        "initially_unreachable": "roll_out",
        "habitat": habitat_settings,
        "episodes_allowed": sorted(set(args.episodes.split())) if args.episodes else None,
        "num_episodes": args.num_episodes,
        "num_shards": args.shard[1],
        "model": dict(model) if model is not None else {"oracle": "shortest_path_follower_1m"},
        # Present only when measures are selected, so a run without them records what it did
        # before they existed.
        **({"extra_measures": extra_measures.declarations(args.measures)} if args.measures else {}),
        "runner_sha256": {
            name: hashlib.sha256((runner_dir / name).read_bytes()).hexdigest()
            for name in runner_files
        },
        "policy_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(policy_dir.glob("*.py"))
        },
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def scene_assets_sha256(scene_paths: Sequence[str | Path]) -> dict[str, str | None]:
    """Bind selected scene geometry, navigation mesh and optional terrain annotations."""
    paths = {
        Path(scene).absolute().with_suffix(suffix)
        for scene in scene_paths
        for suffix in (".glb", ".navmesh", ".house")
    }
    return {str(path): file_sha256(path) if path.is_file() else None for path in sorted(paths)}


def xml_mesh_sha256(model_xml: Path, mesh_names: set[str] | None = None) -> dict[str, str]:
    """Hash the external mesh assets of an XML model, optionally selecting mesh names."""
    import xml.etree.ElementTree as ET

    root = ET.parse(model_xml).getroot()
    directory = model_xml.parent / root.find("compiler").get("meshdir", "")
    return {
        node.get("name", Path(node.get("file")).stem): file_sha256(directory / node.get("file"))
        for node in root.findall("asset/mesh")
        if node.get("file")
        and (mesh_names is None or node.get("name", Path(node.get("file")).stem) in mesh_names)
    }


def collision_mesh_sha256(model_xml: Path) -> dict[str, str]:
    """Bind native body contacts to the external meshes the physical model retains."""
    import mujoco

    from vlnce_eval.g1.physics import load_model

    model = load_model(model_xml, [])
    names = {
        model.mesh(int(model.geom_dataid[i])).name
        for i in range(model.ngeom)
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
        and (model.geom_contype[i] or model.geom_conaffinity[i])
    }
    return xml_mesh_sha256(model_xml, names)


def g1_record(args: argparse.Namespace) -> dict[str, Any]:
    """The settings and inputs of the walking body that a resumed run must share."""
    from vlnce_eval.g1 import executor, planner

    g1_dir = Path(executor.__file__).parent
    physics = None
    reference: dict[str, float] = {}
    if args.physics:
        from vlnce_eval.g1 import physics as body

        physics = {
            "step_s": body.PHYSICS_STEP_S,
            "steps_per_control_tick": body.PHYSICS_STEPS_PER_TICK,
            "ground": "flat; the scene's navmesh decides where the body may go",
            "settle_s": body.SETTLE_S,
            "fall_height_m": body.FALL_HEIGHT_M,
            "fall_tilt_rad": body.FALL_TILT_RAD,
        }
        reference = {
            "support_wait_s": executor.SUPPORT_WAIT_S,
            "reference_foot_height_m": body.REFERENCE_FOOT_HEIGHT_M,
        }
        if args.scene_collision:
            physics["scene_collision"] = {
                "resolution_m": 0.025,
                "height_band_m": [0.05, 1.30],
                "geometry": "runtime triangle raster; vertically extruded greedy boxes",
                "placement": "actual initial root XY and camera heading; fixed initial floor",
            }
            physics["ground"] = "flat support plane with native static scene contacts"
            physics["collision_mesh_sha256"] = collision_mesh_sha256(G1_MODEL)
    return {
        "weights_sha256": {
            name: file_sha256(args.sonic_weights / name) for name in sonic_weights(args.physics)
        },
        "physics": physics,
        "robot_model_sha256": file_sha256(G1_MODEL),
        "step_m": executor.STEP_M,
        "step_rad": executor.STEP_RAD,
        "walk_speed_mps": executor.WALK_SPEED_MPS,
        "position_tolerance_m": executor.POSITION_TOLERANCE_M,
        "yaw_tolerance_rad": executor.YAW_TOLERANCE_RAD,
        "turn_gain": executor.TURN_GAIN,
        "turn_lead_rad": executor.TURN_LEAD_RAD,
        "turn_first_rad": executor.TURN_FIRST_RAD,
        "pursuit_s": executor.PURSUIT_S,
        **reference,
        "replan_frames": planner.REPLAN_FRAMES,
        "follow": (
            "track one fixed SONIC reference per prediction; hand off at double support"
            if args.physics
            else "walk to the end of the fourth moving segment; turn there if it is a turn"
        ),
        "camera_sha256": file_sha256(G1_CAMERA),
        "collision": (
            "MuJoCo static scene boxes; no navmesh root correction"
            if args.scene_collision
            else "navmesh of the task body, with sliding"
        ),
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(g1_dir.glob("*.py"))
        },
    }


def read_protocol(path: Path) -> dict[str, Any] | None:
    """Read an atomically published protocol, refusing corrupt existing records."""
    try:
        recorded = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path} is not a complete protocol record: {exc}") from exc
    if not isinstance(recorded, dict) or "task" not in recorded:
        raise SystemExit(f"{path} is not a complete protocol record")
    return recorded


def write_protocol(path: Path, protocol: Mapping[str, Any]) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(protocol, indent=1) + "\n")
    os.replace(temporary, path)


def checkpoint_refusal(
    path: Path, recorded: Mapping[str, Any], protocol: Mapping[str, Any]
) -> str | None:
    """Why a recorded model run cannot go on with the checkpoint of ``protocol``, or ``None``.

    A record holds a digest of every file the model is loaded from; the files are named, not
    their digests.
    """
    was, now = (
        ((record.get("model") or {}).get("model") or {}).get("sha256") or {}
        for record in (recorded, protocol)
    )
    if not was or not now:
        return None
    changed = [name for name in was if was[name] != now.get(name)]
    if changed:
        return (
            "The checkpoint is not the one of this run. Files whose content differs from what "
            f"{path} records: {', '.join(changed)}. Resume with the checkpoint the run started "
            "with, or start a new run."
        )
    unrecorded = [name for name in now if name not in was]
    if unrecorded:
        return (
            f"This run directory cannot be resumed: {path} records no digest of "
            f"{', '.join(unrecorded)}, so it does not say which checkpoint its finished "
            "episodes were run with. Start a new run."
        )
    return None


def write_or_check_protocol(path: Path, protocol: Mapping[str, Any]) -> None:
    """Serialize shard startup and refuse changed protocol, dataset, or model identities."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        recorded = read_protocol(path)
        if recorded is None:
            write_protocol(path, protocol)
            return
        refusal = checkpoint_refusal(path, recorded, protocol)
        if refusal:
            raise SystemExit(refusal)
        differing = {
            key: (recorded.get(key), protocol.get(key))
            for key in set(recorded) | set(protocol)
            if key not in PROTOCOL_FREE_KEYS and recorded.get(key) != protocol.get(key)
        }
        if differing:
            raise SystemExit(f"{path} records a different protocol: {differing}")


def camera_check(info: Mapping[str, Any]) -> None:
    """Require a server that expects the 720-square, 120-degree front camera of benchmark mode."""
    expected = contract_info()
    contract = info["contract"]
    if contract["frame_hw"] != expected["frame_hw"] or contract["camera"] != expected["camera"]:
        raise SystemExit(f"the policy server expects another camera: {contract}")


def connect_policy_server(
    url: str,
    out_dir: Path,
    shard_index: int,
    attempt: int,
    benchmark_camera: bool = True,
) -> tuple[WaypointClient, dict[str, Any]]:
    """Check the server contract and preserve its complete info per shard and attempt.

    The server declares the benchmark camera. A body with its own camera sends that camera's
    frames instead, so the declaration is checked for the benchmark camera only.
    """
    client = WaypointClient(url, timeout_s=120)
    client.health()
    info = client.info()
    if benchmark_camera:
        camera_check(info)
    (out_dir / SERVER_INFO_FILE.format(shard=shard_index, attempt=attempt)).write_text(
        json.dumps(info, indent=1, default=str)
    )
    print(f"[runner] policy server {url} info: {json.dumps(info, default=str)}", flush=True)
    return client, info


def server_recovers(
    client: WaypointClient,
    wait_s: float = SERVER_RECOVERY_WAIT_S,
    poll_s: float = SERVER_RECOVERY_POLL_S,
) -> bool:
    """Whether the policy server reports ready on ``/health`` within ``wait_s``."""
    try:
        client.wait_until_ready(timeout_s=wait_s, poll_s=poll_s)
    except PolicyServerUnavailable:
        return False
    return True


def record_error(ep_dir: Path, episode_id: str, exc: BaseException) -> None:
    ep_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / ERROR_FILE).write_text(
        json.dumps(
            {
                "episode_id": episode_id,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
                "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            },
            indent=1,
        )
    )


def record_shard_error(
    out_dir: Path,
    shard: tuple[int, int],
    reason: str,
    exc: BaseException,
    episode_id: str,
    episodes_not_attempted: int,
) -> Path:
    """Write ``shard-<k>.error.json``: why the shard stopped before its last episode."""
    shard_index, num_shards = shard
    path = Path(out_dir) / SHARD_ERROR_FILE.format(shard=shard_index)
    path.write_text(
        json.dumps(
            {
                "shard": shard_index,
                "num_shards": num_shards,
                "reason": reason,
                "episode_id": episode_id,
                "error": repr(exc),
                "episodes_not_attempted": int(episodes_not_attempted),
                "exit_code": EXIT_SHARD_ABORTED,
                "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            },
            indent=1,
        )
    )
    return path


def run_shard(
    env,
    policy,
    pending: Sequence[str],
    out_dir: Path,
    shard: tuple[int, int],
    max_steps: int,
    dump_frames: int = 0,
    server_check: Callable[[], bool] | None = None,
    executor: Any = None,
    measures: Sequence[extra_measures.ExtraMeasure] = (),
    save_frames: bool = False,
) -> int:
    """Record episode failures, aborting on server loss or three consecutive failures."""
    (out_dir / SHARD_ERROR_FILE.format(shard=shard[0])).unlink(missing_ok=True)
    errors = 0
    consecutive_failures = 0
    for position, episode_id in enumerate(pending):
        ep_dir = episode_dir(out_dir, episode_id)
        (ep_dir / ERROR_FILE).unlink(missing_ok=True)
        try:
            record = run_episode(
                env,
                policy,
                episode_id,
                max_steps,
                ep_dir,
                dump_frames,
                executor,
                measures,
                save_frames,
            )
        except Exception as exc:  # noqa: BLE001 - record an episode failure before continuing
            errors += 1
            record_error(ep_dir, episode_id, exc)
            print(f"[runner] {episode_id} ERROR {exc!r}", flush=True)
            traceback.print_exc()
            consecutive_failures += 1
            reason = None
            if (
                isinstance(exc, PolicyServerUnavailable)
                and server_check is not None
                and not server_check()
            ):
                reason = "policy server unavailable"
            elif consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                reason = f"{consecutive_failures} consecutive episodes failed"
            if reason is not None:
                not_attempted = len(pending) - position - 1
                path = record_shard_error(out_dir, shard, reason, exc, episode_id, not_attempted)
                print(
                    f"[runner] shard {shard[0]}/{shard[1]} aborted: {reason}; "
                    f"{not_attempted} episodes not attempted ({path})",
                    file=sys.stderr,
                    flush=True,
                )
                return EXIT_SHARD_ABORTED
            continue
        consecutive_failures = 0
        print(
            f"[runner] {episode_id} {record['stop_reason']} success={record.get('success')} "
            f"ne={record.get('distance_to_goal')} actions={record['n_actions']} "
            f"decisions={record['n_decisions']} infer={record['infer_s']['mean']:.3f}s "
            f"wall={record['wall_s']:.0f}s",
            flush=True,
        )
    return 1 if errors else 0


def g1_executor(args: argparse.Namespace, camera: Any) -> Any:
    """The walking body and the camera mounted on it: the SONIC planner's gait, taken as the
    pose or, with ``--physics``, tracked in MuJoCo.
    """
    from vlnce_eval.g1.executor import G1Executor, PhysicsExecutor
    from vlnce_eval.g1.kinematics import MountedCamera
    from vlnce_eval.g1.planner import Gait, SonicPlanner

    planner = SonicPlanner(args.sonic_weights / PLANNER_WEIGHT)
    body: Any = functools.partial(Gait, planner)
    if args.physics:
        from vlnce_eval.g1.physics import SimulatedBody, load_model
        from vlnce_eval.g1.tracker import SonicTracker

        tracker = SonicTracker(*(args.sonic_weights / name for name in TRACKER_WEIGHTS))
        if args.scene_collision:
            from vlnce_eval.g1.scene_collision import SceneBody

            body = functools.partial(SceneBody, planner, tracker, G1_MODEL)
        else:
            body = functools.partial(SimulatedBody, planner, tracker, load_model(G1_MODEL))
    executor_type = PhysicsExecutor if args.physics else G1Executor
    executor = executor_type(body, MountedCamera(G1_MODEL, camera))
    executor.scene_collision = args.scene_collision
    return executor


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # Imported here: the serving interpreter parses options and aggregates without Habitat and
    # without the rendering library, which only a rollout needs.
    from vlnce_eval.habitat_port import VlnceEnv, build_config, protocol_summary
    from vlnce_eval.runner import step_poses

    shard_index, num_shards = args.shard
    requested = args.episodes.split() if args.episodes else None
    max_steps = STEP_CAPS[args.task]
    body_camera = None
    if args.mode == "g1":
        from vlnce_eval.g1.kinematics import BodyCamera

        body_camera = BodyCamera.load(G1_CAMERA)
    config = build_config(
        args.task,
        args.split,
        args.data_root,
        episodes_allowed=requested,
        max_steps=max_steps,
        gpu_id=args.gpu,
        body_camera=body_camera,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    client = None
    model = None
    if args.policy == "model":
        client, info = connect_policy_server(
            args.server_url,
            args.out,
            shard_index,
            args.attempt,
            benchmark_camera=body_camera is None,
        )
        model = model_identity(info)
    habitat_settings = protocol_summary(config)
    if body_camera is None:
        camera = step_poses.benchmark_camera(habitat_settings["camera"])
    else:
        camera = step_poses.link_camera(G1_CAMERA.stem, habitat_settings["camera"], body_camera)
    env = VlnceEnv(config)
    try:
        if requested is None and args.split == "val_unseen":
            if len(env.episode_ids) != EXPECTED_EPISODES[args.task]:
                raise ValueError(f"unexpected full-split episode count: {len(env.episode_ids)}")
        episode_ids = select_episode_ids(
            ordered_episode_ids(env), requested, 0, 1, args.num_episodes
        )
        write_or_check_protocol(
            args.out / PROTOCOL_FILE,
            protocol_record(
                args,
                habitat_settings,
                model,
                camera,
                scene_paths=[env.episode(i).scene_id for i in episode_ids],
            ),
        )
        episode_ids = episode_ids[shard_index::num_shards]
        pending = [i for i in episode_ids if not is_finished(episode_dir(args.out, i))]
        print(
            f"[runner] {args.task}/{args.split} shard {shard_index}/{num_shards}: "
            f"{len(episode_ids)} episodes, {len(pending)} pending, gpu {args.gpu}, "
            f"attempt {args.attempt}",
            flush=True,
        )
        if not pending:
            return 0
        policy = ShortestPathOracle(env) if client is None else client
        executor = None if body_camera is None else g1_executor(args, body_camera)
        server_check = None if client is None else functools.partial(server_recovers, client)
        return run_shard(
            env,
            policy,
            pending,
            args.out,
            args.shard,
            max_steps,
            dump_frames=args.dump_frames,
            server_check=server_check,
            executor=executor,
            measures=extra_measures.select(args.measures),
            save_frames=args.save_frames,
        )
    finally:
        env.close()


if __name__ == "__main__":
    os.environ.setdefault("MAGNUM_LOG", "quiet")
    os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
    sys.exit(main())
