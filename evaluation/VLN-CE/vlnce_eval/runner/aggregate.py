# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize a VLN-CE run directory into ``summary.json`` and ``summary.md``.

Reads ``<run>/episodes/*/metrics.json`` of finished episodes (``.done`` present), counts
``error.json`` files, and reports:

- ``plain_mean``: the plain arithmetic mean of every measure over all finished episodes. An
  unreachable goal has an infinite NE (and oracle NE), which leaves that mean undefined
  (``null``); its SPL counts as 0, because the environment wrapper already resolved habitat's
  ``NaN`` to 0 in ``metrics.json`` (a ``NaN`` that still reaches this module leaves the mean
  ``null`` too).
- ``reported``: the mean of every measure over the episodes where it is finite, the rule the
  published monocular baselines use for unreachable goals. NE and oracle NE are therefore means
  over the episodes with a reachable goal; SPL counts 0 for an unreachable goal (also where it
  is ``NaN``); SR / OSR / nDTW / SDTW are finite for every episode, so their reported means
  equal the plain means.
- counts (expected / finished / errors / unreachable), stop reasons, decision statistics, the
  protocol block copied from ``protocol.json`` and, when the launcher's job script left them,
  the shards' exit codes (``shard-<k>.rc``) and abort records (``shard-<k>.error.json``).
- ``extra_measures``, only for a run that selected some: each one combined over the episodes
  by the rule ``protocol.json`` records for it (see ``vlnce_eval.runner.extra_measures``).

Rates are in percent, distances in metres. Usage::

    python -m vlnce_eval.runner.aggregate RUN_DIR [--expected-episodes N] [--task TASK]

Both files are written even when no episode finished (``complete: false``, every mean
``null``), so a run that was stopped early still leaves its summary. The exit status is 1 when
no episode finished, the expected count is not met, an episode failed, or a recorded shard has
an abort record or an unsuccessful exit status.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vlnce_eval.runner import extra_measures
from vlnce_eval.runner.episode_folder import ERROR_FILE
from vlnce_eval.runner.episode_runner import DONE_MARKER, METRICS_FILE

PROTOCOL_FILE = "protocol.json"
SHARD_RC_GLOB = "shard-*.rc"
SHARD_ERROR_GLOB = "shard-*.error.json"

OFFICIAL_MEASURES = (
    "distance_to_goal",
    "success",
    "spl",
    "path_length",
    "oracle_navigation_error",
    "oracle_success",
    "ndtw",
    "sdtw",
    "steps_taken",
)

RATE_MEASURES = ("success", "spl", "oracle_success", "ndtw", "sdtw")
"""Measures reported in percent."""

UNREACHABLE_RULE = (
    "reported means are over the episodes where the measure is finite (NE and oracle NE skip "
    "unreachable goals); SPL counts 0 for an unreachable goal; SR/OSR/nDTW/SDTW are finite for "
    "every episode, so their means are over all episodes"
)

TABLE_ROWS: dict[str, tuple[tuple[str, str], ...]] = {
    "r2r": (
        ("TL", "path_length"),
        ("NE", "distance_to_goal"),
        ("OSR", "oracle_success"),
        ("SR", "success"),
        ("SPL", "spl"),
    ),
    "rxr": (
        ("NE", "distance_to_goal"),
        ("SR", "success"),
        ("SPL", "spl"),
        ("nDTW", "ndtw"),
        ("SDTW", "sdtw"),
    ),
}
"""Column name -> measure key of the published table row per task."""


def _as_float(value: Any) -> float:
    if value is None:
        return math.nan
    return float(value)


def plain_mean(values: Sequence[float]) -> float | None:
    """Arithmetic mean; ``None`` when empty or when the mean is not finite."""
    if not values:
        return None
    mean = statistics.fmean(values)
    return mean if math.isfinite(mean) else None


def finite_mean(values: Sequence[float]) -> float | None:
    """Mean over the finite entries; ``None`` when there is none."""
    finite = [v for v in values if math.isfinite(v)]
    return statistics.fmean(finite) if finite else None


def load_run(run_dir: Path) -> tuple[list[dict[str, Any]], int, dict[str, Any] | None]:
    """``(finished episode records, error count, protocol)`` of a run directory."""
    episodes_dir = Path(run_dir) / "episodes"
    rows = []
    errors = 0
    for ep_dir in sorted(p for p in episodes_dir.glob("*") if p.is_dir()):
        if (ep_dir / DONE_MARKER).is_file():
            rows.append(json.loads((ep_dir / METRICS_FILE).read_text()))
        elif (ep_dir / ERROR_FILE).is_file():
            errors += 1
    protocol_path = Path(run_dir) / PROTOCOL_FILE
    protocol = json.loads(protocol_path.read_text()) if protocol_path.is_file() else None
    return rows, errors, protocol


def shard_status(run_dir: Path) -> dict[str, dict[str, Any]] | None:
    """Per shard: the exit code the job script recorded (``shard-<k>.rc``; a non-numeric file
    holds the job script's note instead) and the runner's abort record (``shard-<k>.error.json``);
    ``None`` when the run directory has neither.
    """
    status: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(run_dir).glob(SHARD_RC_GLOB)):
        shard = path.name[len("shard-") : -len(".rc")]
        text = path.read_text().strip()
        status.setdefault(shard, {})["exit_code"] = int(text) if text.isdigit() else text
    for path in sorted(Path(run_dir).glob(SHARD_ERROR_GLOB)):
        shard = path.name[len("shard-") : -len(".error.json")]
        status.setdefault(shard, {})["error"] = json.loads(path.read_text())
    return status or None


def summarize(
    rows: Sequence[Mapping[str, Any]],
    task: str,
    expected_episodes: int | None = None,
    errors: int = 0,
    protocol: Mapping[str, Any] | None = None,
    shards: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate finished episode records (see the module docstring for the rules)."""
    if task not in TABLE_ROWS:
        raise ValueError(f"task must be one of {sorted(TABLE_ROWS)}, got {task!r}")
    columns = {key: [_as_float(r.get(key)) for r in rows] for key in OFFICIAL_MEASURES}
    present = {
        key for key, values in columns.items() if values and not all(math.isnan(v) for v in values)
    }
    ne = columns["distance_to_goal"]
    unreachable = [not math.isfinite(v) for v in ne]

    def scale(key: str, value: float | None) -> float | None:
        if value is None:
            return None
        return 100.0 * value if key in RATE_MEASURES else value

    plain = {
        key: (scale(key, plain_mean(columns[key])) if key in present else None)
        for key in OFFICIAL_MEASURES
    }
    reported = {
        key: (scale(key, finite_mean(columns[key])) if key in present else None)
        for key in OFFICIAL_MEASURES
    }
    # The unreachable rule: NE over finite episodes, SPL 0 where the measure's value is NaN.
    spl_zeroed = [0.0 if math.isnan(v) else v for v in columns["spl"]]
    reported["spl"] = scale("spl", plain_mean(spl_zeroed)) if "spl" in present else None
    reported["distance_to_goal"] = finite_mean(ne) if "distance_to_goal" in present else None

    if expected_episodes is None and (protocol or {}).get("episodes_allowed"):
        expected_episodes = len(protocol["episodes_allowed"])
    finished = len(rows)
    shards_succeeded = all(
        status.get("exit_code") == 0 and "error" not in status for status in (shards or {}).values()
    )
    complete = (
        finished > 0
        and errors == 0
        and shards_succeeded
        and (expected_episodes is None or finished == expected_episodes)
    )
    stop_reasons = Counter(str(r.get("stop_reason")) for r in rows)
    infer_means = [
        float(r["infer_s"]["mean"])
        for r in rows
        if isinstance(r.get("infer_s"), Mapping) and r["infer_s"].get("n")
    ]
    decision_stats = {
        "mean_n_decisions": plain_mean([_as_float(r.get("n_decisions")) for r in rows]),
        "mean_n_actions": plain_mean([_as_float(r.get("n_actions")) for r in rows]),
        "mean_n_still_chunks": plain_mean([_as_float(r.get("n_still_chunks")) for r in rows]),
        "mean_infer_s": plain_mean(infer_means),
        "mean_wall_s": plain_mean([_as_float(r.get("wall_s")) for r in rows]),
    }
    row = [(name, reported[key]) for name, key in TABLE_ROWS[task]]
    summary = {
        "task": task,
        "episodes": {
            "expected": expected_episodes,
            "finished": finished,
            "errors": int(errors),
            "unreachable": int(sum(unreachable)),
            "initially_unreachable": sum(bool(r.get("initially_unreachable", False)) for r in rows),
        },
        "complete": complete,
        "rates_in_percent": True,
        "plain_mean": plain,
        "reported": reported,
        "unreachable_rule": UNREACHABLE_RULE,
        "row": {"columns": [name for name, _ in row], "values": [value for _, value in row]},
        "stop_reasons": dict(sorted(stop_reasons.items())),
        "decisions": decision_stats,
        "protocol": dict(protocol) if protocol else None,
        "shards": {k: dict(v) for k, v in shards.items()} if shards else None,
    }
    declared = (protocol or {}).get("extra_measures")
    if declared:
        summary["extra_measures"] = extra_measures.combine_episodes(rows, declared)
    return summary


def _fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _body(protocol: Mapping[str, Any]) -> str:
    """The mode of a run, saying when its G1 was simulated under physics."""
    physics = (protocol.get("g1") or {}).get("physics")
    return f"{protocol.get('mode', '?')}{' with physics' if physics else ''}"


def render_markdown(summary: Mapping[str, Any]) -> str:
    """The summary as a short markdown report (table row first)."""
    protocol = summary.get("protocol") or {}
    episodes = summary["episodes"]
    body = _body(protocol)
    title = " / ".join(
        [str(protocol.get(k, summary["task"] if k == "task" else "?")) for k in ("task", "policy")]
        + [body]
    )
    lines = [f"# VLN-CE summary: {title}", ""]
    columns = summary["row"]["columns"]
    lines.append("| Episodes | " + " | ".join(columns) + " |")
    lines.append("| --- | " + " | ".join("---" for _ in columns) + " |")
    lines.append(
        f"| {episodes['finished']}"
        + ("" if episodes["expected"] is None else f"/{episodes['expected']}")
        + " | "
        + " | ".join(_fmt(v) for v in summary["row"]["values"])
        + " |"
    )
    lines.append("")
    lines.append(
        f"- episodes: finished {episodes['finished']}, expected {episodes['expected']}, "
        f"errors {episodes['errors']}, unreachable goals {episodes['unreachable']}; "
        f"complete: {summary['complete']}"
    )
    lines.append(
        f"- rates in percent, distances in metres; unreachable rule: {summary['unreachable_rule']}"
    )
    lines.append(
        "- stop reasons: " + ", ".join(f"{k} {v}" for k, v in summary["stop_reasons"].items())
    )
    decisions = summary["decisions"]
    lines.append(
        f"- per episode: decisions {_fmt(decisions['mean_n_decisions'], 1)}, "
        f"actions {_fmt(decisions['mean_n_actions'], 1)}, "
        f"still chunks {_fmt(decisions['mean_n_still_chunks'], 1)}, "
        f"infer {_fmt(decisions['mean_infer_s'], 3)} s, wall {_fmt(decisions['mean_wall_s'], 1)} s"
    )
    shards = summary.get("shards")
    if shards:
        parts = []
        for shard, status in shards.items():
            text = f"{shard}: exit {status.get('exit_code', '?')}"
            if "error" in status:
                text += f" ({status['error'].get('reason')})"
            parts.append(text)
        lines.append("- shards: " + ", ".join(parts))
    plain = summary["plain_mean"]
    reported = summary["reported"]
    # A measure with a reported mean but no plain one has a non-finite value in some episode.
    undefined = [
        k for k in OFFICIAL_MEASURES if plain.get(k) is None and reported.get(k) is not None
    ]
    lines.append(
        "- plain means over all finished episodes: "
        + ", ".join(
            f"{k} {_fmt(plain[k], 3)}" for k in OFFICIAL_MEASURES if plain.get(k) is not None
        )
        + (f" (undefined over unreachable goals: {', '.join(undefined)})" if undefined else "")
    )
    for name, measure in (summary.get("extra_measures") or {}).items():
        lines.append(
            f"- extra measure {name}: {_fmt(measure['value'], 3)} {measure['unit']} "
            f"({measure['combine']} over {measure['episodes']} episodes)"
        )
    if protocol:
        stop = protocol.get("stop_rule", {})
        guard = protocol.get("no_progress", {})
        lines.append(
            f"- protocol: task {protocol.get('task')} split {protocol.get('split')}, "
            f"policy {protocol.get('policy')}, body {body}, "
            f"step {protocol.get('forward_step_m')} m / turn {protocol.get('turn_angle_deg')} deg, "
            f"{protocol.get('max_episode_steps')} actions, "
            f"success {protocol.get('success_distance_m')} m; "
            f"prediction horizon {protocol.get('horizon')}, at most {protocol.get('max_actions')} "
            f"actions per decision; stationary segment bounds {stop.get('segment_x_m')} m / "
            f"{stop.get('segment_yaw_rad')} rad; no progress ends the episode without STOP: "
            f"more than {guard.get('count_gt')} repeats of the distance to the goal within "
            f"{guard.get('epsilon_m')} m"
        )
        if protocol.get("mode") == "benchmark":
            lines.append(
                "- not the official VLN-CE protocol in every point (camera, step cap, "
                'no-progress rule; on RxR also the body and the turn angle): see "Protocol" in '
                "the README of the evaluation"
            )
        if protocol.get("num_episodes") or protocol.get("episodes_allowed"):
            lines.append("- part of the split only: not scores of the split")
        lines.append(f"- history: {protocol.get('history')}; instruction kept unchanged")
        lines.append(f"- exec policy: {protocol.get('exec_policy')}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--expected-episodes", type=int, default=None)
    parser.add_argument(
        "--task", choices=sorted(TABLE_ROWS), default=None, help="defaults to protocol.json"
    )
    args = parser.parse_args(argv)
    rows, errors, protocol = load_run(args.run_dir)
    task = args.task or (protocol or {}).get("task")
    if task is None:
        parser.error("no protocol.json in the run dir; pass --task")
    summary = summarize(
        rows, task, args.expected_episodes, errors, protocol, shard_status(args.run_dir)
    )
    (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    text = render_markdown(summary)
    (args.run_dir / "summary.md").write_text(text)
    print(text, end="")
    if not rows:
        print(
            f"[aggregate] no finished episodes under {args.run_dir} ({errors} errors)",
            file=sys.stderr,
        )
        return 1
    if not summary["complete"]:
        print(
            f"[aggregate] INCOMPLETE: {summary['episodes']['finished']} of "
            f"{args.expected_episodes} episodes ({errors} errors)",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
