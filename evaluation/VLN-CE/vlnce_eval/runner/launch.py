# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Start ``scripts/launch_eval.sh`` from Python and follow its run.

The launcher stays in the foreground and prints little while a run goes: the runner writes to
``shard-<k>.out`` of the run directory, the policy server to ``server-shard-<k>.out``, and the
server appends a line to ``_server/policy_requests_<port>.jsonl`` for every prediction, the
first of them for its own warm-up. :func:`follow_launch` starts the launcher, prints what
these files gain while it runs and returns the run directory of a complete run.

Only the standard library is needed, so a process in the model interpreter can launch a run.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

RUN_DIR_LINE = "[vlnce] run_dir="
"""Start of the line with which the launcher names its run directory."""
RUNNER_OUTPUT = "shard-*.out"
SERVER_OUTPUT = "server-shard-*.out"
REQUEST_LOGS = "_server/policy_requests_*.jsonl"
LINE_LIMIT = 160
"""Characters of a followed line that are printed: the runner prints the server's whole
description on one line."""
LAST_LINES = 15
LAST_LINE_LIMIT = 400
"""Lines of the launcher and of each output file that an error quotes, and their length."""


class LaunchError(RuntimeError):
    """The launcher did not complete a run. The message quotes the last lines of the launcher
    and of what its runner and its policy server wrote.
    """


def _new_lines(path: Path, read: dict[Path, int]) -> list[str]:
    """The complete lines a file gained since the last call."""
    try:
        with open(path, "rb") as handle:
            handle.seek(read.get(path, 0))
            data = handle.read()
    except FileNotFoundError:
        return []
    complete = data.rfind(b"\n") + 1
    read[path] = read.get(path, 0) + complete
    return data[:complete].decode(errors="replace").splitlines()


def _request(line: str) -> str:
    """What a line of the server's request log says, in a few words."""
    row = json.loads(line)
    seconds = row["timings"]["infer_s"]
    if row["episode_id"] == "warmup":
        return f"[policy] warm-up request: {seconds:.1f} s"
    return (
        f"[policy] episode {row['episode_id']}, prediction {row['request_index']} from the "
        f"frames of steps {row['frame_indices']}: {seconds:.2f} s"
    )


def _progress(run_dir: Path, read: dict[Path, int]) -> list[str]:
    """What the files of a run gained since the last call, as lines to print.

    Of the runner's and the server's output only the lines these programs mark with ``[`` are
    kept: the rest is the logging of libraries.
    """
    # In the order things happen within one look: a prediction, then what the runner makes of
    # it, and the server says it is ready after its warm-up and stops after the runner.
    lines = []
    for path in sorted(run_dir.glob(REQUEST_LOGS)):
        lines += [_request(line) for line in _new_lines(path, read)]
    for pattern in (RUNNER_OUTPUT, SERVER_OUTPUT):
        for path in sorted(run_dir.glob(pattern)):
            marked = (line for line in _new_lines(path, read) if line.startswith("["))
            lines += [line[:LINE_LIMIT] for line in marked]
    return lines


def _last_lines(path: Path) -> str:
    lines = path.read_text(errors="replace").splitlines()[-LAST_LINES:]
    return f"\nLast lines of {path.name}:\n" + "\n".join(line[:LAST_LINE_LIMIT] for line in lines)


def follow_launch(
    command: Sequence[str], environment: Mapping[str, str], poll_s: float = 1.0
) -> Path:
    """Run the launcher and print the progress of its run until it ends.

    An interrupt (``KeyboardInterrupt``, which is what interrupting a notebook kernel raises)
    is passed to the launcher as ``SIGTERM``, on which it stops its runner and its policy
    server and still writes a summary; the interrupt is raised again once the launcher has
    ended. A second interrupt kills the launcher and everything it started.

    Args:
        command: ``scripts/launch_eval.sh`` and its options.
        environment: The environment of the launcher, with the variables it reads.
        poll_s: Seconds between two looks at the files of the run.

    Returns:
        The run directory.

    Raises:
        LaunchError: The launcher ended with another status than 0: 2 when one of its checks
            failed, 1 when the run is not complete or an episode failed.
    """
    process = subprocess.Popen(
        list(command),
        env=dict(environment),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        # The launcher is the leader of its own process group, so that an interrupt of this
        # process reaches it only through the handler below.
        start_new_session=True,
    )
    said: queue.SimpleQueue[str] = queue.SimpleQueue()

    def listen() -> None:
        for line in process.stdout:
            said.put(line.rstrip("\n"))

    listener = threading.Thread(target=listen, daemon=True)
    listener.start()
    run_dir = None
    own_lines: list[str] = []
    read: dict[Path, int] = {}
    followed = False

    def report(ended: bool) -> None:
        """Print what the launcher said and what its run wrote since the last call."""
        nonlocal run_dir, followed
        own = []
        named = 0
        while not said.empty():
            own.append(said.get())
            if own[-1].startswith(RUN_DIR_LINE):
                run_dir = Path(own[-1][len(RUN_DIR_LINE) :])
                named = len(own)
        own_lines.extend(own)
        progress = _progress(run_dir, read) if run_dir is not None else []
        # The launcher speaks before its run writes anything, and again when the run is over.
        # A short run can be over at the first look: what the launcher said up to the line
        # with its run directory still comes first.
        before = named if followed or ended else len(own)
        for line in own[:before] + progress + own[before:]:
            print(line, flush=True)
        followed = followed or bool(progress)

    interrupted = False
    while True:
        try:
            ended = process.poll() is not None
            if ended:
                # The launcher's output passes through another process, which ends after it.
                listener.join(timeout=10.0)
            report(ended)
            if ended:
                break
            time.sleep(poll_s)
        except KeyboardInterrupt:
            if interrupted:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                raise
            interrupted = True
            print("[follow] interrupted: asking the launcher to stop its run", flush=True)
            # The launcher stops its run on TERM as on INT. INT would not reach a launcher
            # that was started where INT is ignored, as in a job in the background of a script.
            process.send_signal(signal.SIGTERM)
    if interrupted:
        raise KeyboardInterrupt
    if process.returncode != 0:
        outputs: list[Path] = []
        what = " before it started a run"
        if run_dir is not None and run_dir.is_dir():
            outputs = sorted([*run_dir.glob(RUNNER_OUTPUT), *run_dir.glob(SERVER_OUTPUT)])
            what = f": the run in {run_dir} is not complete"
        raise LaunchError(
            f"The launcher ended with status {process.returncode}{what}.\nIts last lines:\n"
            + "\n".join(line[:LAST_LINE_LIMIT] for line in own_lines[-LAST_LINES:])
            + "".join(_last_lines(path) for path in outputs)
        )
    return run_dir


def simulator_command(
    python: str | Path, arguments: Sequence[str], gl_shim: str | Path = ""
) -> list[str]:
    """The command that runs the simulator interpreter where the launcher's job would run it.

    habitat-sim renders through EGL. On a machine whose ``ldconfig`` does not list all three of
    ``libEGL.so.1``, ``libOpenGL.so.0`` and ``libGL.so.1``, the job script of the launcher
    sources the script that ``VLNCE_GL_SHIM`` names before it starts the interpreter, and so
    does this command.

    Args:
        python: The simulator interpreter (``HABITAT_PYTHON``).
        arguments: Its arguments.
        gl_shim: The script ``VLNCE_GL_SHIM`` names, or nothing.
    """
    command = [str(python), *arguments]
    if not gl_shim:
        return command
    # $0 is the script to source and "$@" the command, as the arguments after the text give them.
    # The test is gl_libraries_listed of scripts/launch_eval.sh.
    needed = (
        'listed="$(PATH="$PATH:/sbin:/usr/sbin" ldconfig -p 2>/dev/null)"; missing=; '
        "for library in libEGL.so.1 libOpenGL.so.0 libGL.so.1; do "
        '[[ "$listed" == *"$library"* ]] || missing=1; done; '
        '[[ -z "$missing" ]] || source "$0" || exit 2'
    )
    return ["bash", "-c", f'{needed}; exec "$@"', str(gl_shim), *command]
