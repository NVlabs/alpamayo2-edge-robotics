# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The G1 sample passes the embodiment name of a checkpoint to its training unchanged.

``data/g1/e2e.sh`` runs here with one stand-in for its three interpreters, which answers
``g1_tools.py embodiment`` from a file of the checkpoint and records what the training command
receives. The command itself is tested in this interpreter.

``evaluation/VLN-CE/scripts/eval_g1.sh`` runs with a stand-in for its launcher: as a dry run
for the episodes it selects by default, with ``--limit`` and with ``--full``, and with finished
stand-in results for the first line of ``results.md``.
"""

import json
import os
import runpy
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from alpamayo2_edge_robotics.checkpoint import REQUIRED_FILES

RELEASE = Path(__file__).resolve().parents[1]
INTERPRETER = """\
#!/usr/bin/env bash
case " $* " in
  *" embodiment "*) cat "${!#}/name" ;;
  *" --help "*) echo "--dataset" ;;
  *" alpamayo2edge_robotics_sft.train "*)
    printf '%s\\0' "$@" > "$RECEIVED/arguments"
    printf '%s' "$G1_EMBODIMENT" > "$RECEIVED/name" ;;
esac
"""
FROM_ENVIRONMENT = "embodiment=${oc.env:G1_EMBODIMENT}"
IN_SECOND_PASS = "data.collator.embodiment=\\${oc.env:G1_EMBODIMENT}"

pytestmark = pytest.mark.skipif(
    not (shutil.which("bash") and shutil.which("flock")), reason="e2e.sh needs bash and flock"
)


def run_sample(folder: Path, name: str | None, *overrides: str, train_only: bool = True):
    """Run ``e2e.sh`` on a checkpoint whose embodiment is ``name``, or which the command refuses.

    Returns the process, and the name and the arguments that the training received.
    """
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", 18000)) == 0:
            pytest.skip("port 18000 is in use, where e2e.sh starts no run")
    repository = folder / "repository"
    if not repository.exists():
        evaluation = "evaluation/VLN-CE"
        rosters = f"{evaluation}/vlnce_eval/configs/episodes/g1"
        shutil.copytree(RELEASE / rosters, repository / rosters)
        (repository / evaluation / "scripts").mkdir()
        record = 'printf "%s\\n" "$@" >> "$RECEIVED/evaluation"\n'
        (repository / evaluation / "scripts/eval_g1.sh").write_text(record)
        for made in ("repository/data/g1/dataset", "data/sonic_weights", "recipe", "checkpoint"):
            (folder / made).mkdir(parents=True)
        (repository / "data/g1/dataset/episode").write_text("poses")
        shutil.copy(RELEASE / "data/g1/e2e.sh", repository / "data/g1/e2e.sh")
        (folder / "python").write_text(INTERPRETER)
        (folder / "python").chmod(0o755)
    if name is not None:
        (folder / "checkpoint/name").write_text(name + "\n")
    received = folder / "received"
    shutil.rmtree(received, ignore_errors=True)
    received.mkdir()
    environment = {
        "PATH": os.environ["PATH"],
        "BASE_CHECKPOINT": str(folder / "checkpoint"),
        "VLNCE_DATA_ROOT": str(folder / "data"),
        "RECIPE": str(folder / "recipe"),
        "G1_WORK_DIR": str(folder / "work"),
        "TRAIN_ONLY": "1" if train_only else "0",
        "RECEIVED": str(received),
        **dict.fromkeys(
            ("HABITAT_PYTHON", "TRAIN_PYTHON", "VLNCE_SERVER_PYTHON"), str(folder / "python")
        ),
    }
    done = subprocess.run(
        ["bash", repository / "data/g1/e2e.sh", *overrides],
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if not (received / "arguments").exists():
        return done, None, None
    arguments = (received / "arguments").read_text().split("\0")[:-1]
    return done, (received / "name").read_text(), arguments


@pytest.mark.parametrize(
    "name",
    [
        "indoor",
        "true",
        "wheelbase,v2",
        ' it\'s "a=b" [c] ',
        "back\\slash",
        "{a: b}\n",
        "${oc.env:HOME}",
        "???",
    ],
)
def test_the_training_reads_the_name_from_the_environment(tmp_path, name):
    done, read, arguments = run_sample(tmp_path, name, "trainer.logging_steps=5")
    assert done.returncode == 0, done.stderr
    assert read == name
    overrides = arguments[arguments.index("alpamayo2edge_robotics_sft.train") + 1 :]
    assert overrides[overrides.index(FROM_ENVIRONMENT) - 1] == "trainer.logging_steps=5"
    assert "embodiment=" + name not in overrides
    # Hydra resolves the collator's arguments twice: see e2e.sh.
    assert (IN_SECOND_PASS in overrides) == ("${" in name or name == "???")


def test_a_full_run_evaluates_every_episode_and_the_smoke_run_twenty(tmp_path):
    # Both calls of a run: the check before the training and the evaluation after it.
    assert run_sample(tmp_path, "indoor", train_only=False)[0].returncode == 0
    full = (tmp_path / "received/evaluation").read_text().splitlines()
    work = tmp_path / "work/full"
    both = ["--tasks", "r2r rxr", "--out"]
    assert full == [
        *[str(tmp_path / "checkpoint"), *both, f"{work}/.eval-preflight", "--dry-run", "--full"],
        *[f"{work}/export", *both, f"{work}/eval", "--full"],
    ]
    assert run_sample(tmp_path, "indoor", "--smoke")[0].returncode == 0
    smoke = (tmp_path / "received/evaluation").read_text().splitlines()
    work = tmp_path / "work/smoke"
    one = ["--tasks", "r2r", "--out"]
    assert smoke == [
        *[
            str(tmp_path / "checkpoint"),
            *one,
            f"{work}/.eval-preflight",
            "--dry-run",
            "--limit",
            "20",
        ],
        *[f"{work}/export", *one, f"{work}/eval", "--limit", "20"],
    ]


@pytest.fixture(autouse=True)
def eight_gpus(monkeypatch):
    """``eval_g1.sh`` reads ``GPUS``: the tests do not depend on the one of the shell."""
    monkeypatch.setenv("GPUS", "8")


LISTS = RELEASE / "evaluation/VLN-CE/vlnce_eval/configs/episodes/g1"
ROSTERS = {task: (LISTS / f"{task}_episodes.txt").read_text().split() for task in ("r2r", "rxr")}


def evaluated(folder: Path, *options: str):
    """Dry-run ``eval_g1.sh`` with a stand-in for the launcher; the episodes it selects."""
    package = folder / "package"
    if not package.exists():
        rosters = "vlnce_eval/configs/episodes/g1"
        shutil.copytree(RELEASE / "evaluation/VLN-CE" / rosters, package / rosters)
        (package / "scripts").mkdir()
        shutil.copy(RELEASE / "evaluation/VLN-CE/scripts/eval_g1.sh", package / "scripts")
        (package / "scripts/launch_eval.sh").write_text("exit 0\n")
    command = ["bash", package / "scripts/eval_g1.sh", folder, "--dry-run", *options]
    done = subprocess.run(command, capture_output=True, text=True, timeout=300)
    out = Path(options[options.index("--out") + 1])
    return done, {task: (out / f"{task}_episodes.txt").read_text().splitlines() for task in ROSTERS}


def spread(ids: list[str], count: int) -> list[str]:
    """The episodes that ``launch_eval.sh --num-episodes`` takes: ``select_episode_ids``."""
    return [ids[(2 * k + 1) * len(ids) // (2 * count)] for k in range(count)]


def test_the_g1_evaluation_takes_fifty_episodes_of_each_task_unless_told(tmp_path):
    done, selected = evaluated(tmp_path, "--out", str(tmp_path / "default"))
    assert done.returncode == 0, done.stderr
    assert selected == {task: spread(ids, 50) for task, ids in ROSTERS.items()}
    done, selected = evaluated(tmp_path, "--out", str(tmp_path / "seven"), "--limit", "7")
    assert done.returncode == 0, done.stderr
    assert selected == {task: spread(ids, 7) for task, ids in ROSTERS.items()}
    for folder, options in (("full", ["--full"]), ("above", ["--limit", "5000"])):
        done, selected = evaluated(tmp_path, "--out", str(tmp_path / folder), *options)
        assert done.returncode == 0, done.stderr
        assert selected == ROSTERS


def test_the_g1_evaluation_refuses_two_selections_and_a_folder_of_another(tmp_path):
    done, _ = evaluated(tmp_path, "--out", str(tmp_path / "default"))
    assert done.returncode == 0, done.stderr
    command = ["bash", tmp_path / "package/scripts/eval_g1.sh", tmp_path, "--dry-run"]
    unused = ["--out", tmp_path / "unused"]
    for options in (["--full", "--limit", "5"], ["--limit", "5", "--full"]):
        both = subprocess.run([*command, *unused, *options], capture_output=True, text=True)
        assert both.returncode == 2 and "cannot be combined" in both.stderr
    none = subprocess.run([*command, *unused, "--limit", "0"], capture_output=True, text=True)
    assert none.returncode == 2 and "must be positive" in none.stderr
    first = subprocess.run(["bash", command[1], "--full", tmp_path], capture_output=True, text=True)
    assert first.returncode == 2 and "Usage" in first.stderr
    typo = [*command, "--out", tmp_path / "typo", "--tasks", "r2r rx"]
    typo = subprocess.run(typo, capture_output=True, text=True)
    assert typo.returncode == 2 and "unknown task rx" in typo.stderr
    assert not (tmp_path / "typo/r2r_episodes.txt").exists()
    other = [*command, "--out", tmp_path / "default", "--full"]
    other = subprocess.run(other, capture_output=True, text=True)
    assert other.returncode == 2 and "use a new --out" in other.stderr
    # As many episodes, but other ones: the first fifty of the list.
    listed = tmp_path / "default/r2r_episodes.txt"
    listed.chmod(0o600)
    listed.write_text("".join(f"{name}\n" for name in ROSTERS["r2r"][:50]))
    other = subprocess.run(
        [*command, "--out", tmp_path / "default"], capture_output=True, text=True
    )
    assert other.returncode == 2 and "use a new --out" in other.stderr
    # The folder of one task, then both tasks of another selection: refused before the task
    # that has no list yet gets one.
    one = [*command, "--out", tmp_path / "one"]
    assert subprocess.run([*one, "--tasks", "rxr"], capture_output=True).returncode == 0
    other = subprocess.run([*one, "--full"], capture_output=True, text=True)
    assert other.returncode == 2 and "use a new --out" in other.stderr
    assert not (tmp_path / "one/r2r_episodes.txt").exists()


LAUNCHER = """\
while (($#)); do
  case "$1" in --episodes-file) listed=$2 ;; --measures) measure=$2 ;; esac
  shift
done
run="$VLNCE_OUTPUT_ROOT/run"
mkdir -p "$run"
: > "$run/run.env"
while read -r episode; do
  mkdir -p "$run/episodes/$episode"
  printf '{\\n "success": 1.0,\\n "stop_reason": "stop",\\n "extra_measures": {\\n  "%s": 1.0\\n }\\n}\\n' \\
    "$measure" > "$run/episodes/$episode/metrics.json"
  : > "$run/episodes/$episode/.done"
done < "$listed"
"""


def test_the_results_of_the_g1_evaluation_name_the_episodes_they_are_of(tmp_path):
    # Not a dry run: a stand-in launcher finishes every listed episode, `true` is the aggregate.
    evaluated(tmp_path, "--out", str(tmp_path / "dry"))
    package = tmp_path / "package"
    (package / "scripts/launch_eval.sh").write_text(LAUNCHER)
    mesh = package / "third_party/sonic/gear_sonic_deploy/g1/meshes/pelvis.STL"
    mesh.parent.mkdir(parents=True)
    mesh.write_text("solid")
    (package / "vlnce_eval/configs/episodes/g1/rxr_episodes.txt").write_text("7 8 9\n")
    spread = ", spread evenly over the list of each task."
    for name, options, first in (
        ("few", ["--limit", "1"], "Evaluated: 1 r2r episode and 1 rxr episode" + spread),
        (
            "all",
            ["--full", "--tasks", "rxr"],
            "Evaluated: 3 rxr episodes, every episode of each task (--full).",
        ),
    ):
        command = ["bash", package / "scripts/eval_g1.sh", tmp_path, "--out", tmp_path / name]
        done = subprocess.run(
            [*command, *options],
            env={**os.environ, "HABITAT_PYTHON": "true"},
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr
        results = (tmp_path / name / "results.md").read_text().splitlines()
        assert results[:2] == [first, ""]
        assert results[4] == "| 100.00 | 100.00 | 100.00 |"


def test_a_checkpoint_that_the_command_refuses_stops_the_sample(tmp_path):
    done, _, arguments = run_sample(tmp_path, None)
    assert done.returncode == 1 and arguments is None
    assert not (tmp_path / "work/full/.render.done").exists()


def test_a_run_with_another_embodiment_needs_a_new_folder(tmp_path):
    assert run_sample(tmp_path, "indoor")[0].returncode == 0
    done, _, arguments = run_sample(tmp_path, "legs")
    assert done.returncode == 1 and arguments is None
    assert "The inputs or training settings changed" in done.stderr


def test_the_embodiment_command_refuses_a_malformed_index_in_one_line(
    tmp_path, monkeypatch, capsys
):
    for name in REQUIRED_FILES:
        (tmp_path / name).write_text("{}")
    names = {"embodiment_names": ["indoor"], "action_interval_s": [0.0]}
    (tmp_path / "config.json").write_text(json.dumps(names))
    monkeypatch.syspath_prepend(str(RELEASE / "evaluation/VLN-CE"))
    monkeypatch.setattr(sys, "argv", ["g1_tools.py", "embodiment", str(tmp_path)])
    # Python prints the message of a SystemExit to stderr and exits with status 1.
    with pytest.raises(SystemExit) as refused:
        runpy.run_path(str(RELEASE / "data/g1/g1_tools.py"), run_name="__main__")
    index = tmp_path / "model.safetensors.index.json"
    refusal = f"Checkpoint {tmp_path} cannot be used: Malformed checkpoint index {index}: "
    assert refused.value.code.startswith(refusal) and "\n" not in refused.value.code
    assert capsys.readouterr().out == ""
