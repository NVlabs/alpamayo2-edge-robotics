# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Extra measures: one number per episode beyond the nine official VLN-CE measures.

The official measures stay inside habitat-lab. An extra measure is a small class that follows
an episode through the calls of the episode loop and returns one number when the episode is
over. It declares its ``name``, its ``unit`` and how the numbers of the episodes ``combine`` in
the summary (``mean``, ``sum``, ``min`` or ``max``), and is registered under its name::

    @register
    class Turns(ExtraMeasure):
        \"\"\"Turn actions of an episode.\"\"\"

        name = "turns"
        unit = "actions"
        combine = "mean"

        def reset(self, step, episode):
            self._turns = 0

        def step(self, step):
            self._turns += step["action"] in ("turn_left", "turn_right")

        def result(self):
            return float(self._turns)

Selecting measures imports every module of this package, so a measure added as one file here
is selected by its name: ``--measures turns``. The launcher does this before the simulator's
libraries are set up, so a module here must import without the simulator; a measure that
needs it imports it inside its methods. No measure is selected by default. A run
records its selection in ``protocol.json``, each episode's numbers in ``metrics.json`` under
``extra_measures``, and their combination in ``summary.json``. A measure that has more to keep
than its number writes files of its own into the folder of the episode (:class:`EpisodeInfo`).
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import inspect
import math
import pkgutil
import re
import statistics
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vlnce_eval.runner.episode_folder import RUN_ENTRIES

COMBINE: dict[str, Callable[[Sequence[float]], float]] = {
    "mean": statistics.fmean,
    "sum": math.fsum,
    "min": min,
    "max": max,
}
"""How the numbers of the episodes combine into the number of a run."""

_REGISTRY: dict[str, type[ExtraMeasure]] = {}


@dataclass(frozen=True)
class EpisodeInfo:
    """The episode that starts, as :meth:`ExtraMeasure.reset` is told of it.

    In ``out_dir`` a measure owns the files ``<name>.<suffix>``, which are its ``name``, a dot and
    anything after it (``<name>.jsonl``, ``<name>.poses.jsonl.gz``), and the folder ``<name>/``,
    and nothing else. A name has only letters, digits and ``_``, so no two measures own the same
    path, and a name that would own a file or folder the run keeps there is not registered.
    Everything else there is the run's or another measure's, and a measure must not change it;
    nothing checks what a measure writes. An episode that raised an error is run again in the same
    folder, so a measure writes its files anew. ``.done`` is written after
    :meth:`ExtraMeasure.result` has returned.
    """

    episode_id: str
    """Id of the episode in its dataset."""
    scene_path: Path
    """The scene file the simulator loaded, as an absolute path, so that it and the files next
    to it can be read."""
    out_dir: Path
    """The folder of the episode in the run directory, ``episodes/<id>``. It exists."""


@dataclass(frozen=True)
class GaitFrame:
    """G1 mode only: 1/30 s of the body's walk, after the scene accepted the motion or
    stopped it.

    The two arrays are in different frames. ``body_pose`` is in the planar frame of the gait:
    z is up and the ground is flat at z = 0, whatever the scene's ground does.
    ``world_position`` is in the simulator's frame: y is up and the ground is where the scene
    has it. The planar axes x, y, z are the simulator's x, -z, y, and the pelvis is over
    ``world_position``, within 0.1 mm: a point ``[x, y, z]`` of the planar frame is at
    ``[x, world_position[1] + z, -y]`` in the simulator's frame.

    The arrays are copies made for this frame, the same for every measure of the run: a
    measure may keep them, and nothing it does with them reaches the body.
    """

    body_pose: np.ndarray
    """``(36,)``: ``[x, y, z, qw, qx, qy, qz]`` of the pelvis in the planar frame (metres, z
    from flat ground), then the 29 joint angles (radians) in the order of the G1 MuJoCo
    model. float32 from the kinematic body, float64 from the simulated one."""
    blocked: bool
    """Whether the scene's navmesh stopped the body short of where its gait went in this
    frame."""
    world_position: np.ndarray
    """``(3,)`` float32: the ground point of the body in the simulator's frame (metres), which
    a step row holds as ``world_position``."""
    walking: bool
    """Whether the command of this frame was a walk, not a turn on the spot or standing."""
    scene_contact_recent: bool = False
    """Native scene contact within the preceding second; false outside scene physics."""


class ExtraMeasure:
    """One number per episode, from what the episode loop sees.

    A subclass sets the three declarations and overrides the calls it needs. One instance
    serves every episode of a run, so ``reset`` starts from nothing. An episode that raises
    an error never reaches ``result``: the next call is the ``reset`` of the next episode.
    """

    name: str
    """Key of the measure on the command line and in the result files: letters, digits, ``_``."""
    unit: str
    """Unit of the number, for the reader of a summary: ``m``, ``frames``, ..."""
    combine: str
    """How episodes combine in the summary: a key of :data:`COMBINE`."""

    def reset(self, step: Mapping[str, Any], episode: EpisodeInfo) -> None:
        """An episode starts.

        Args:
            step: Its first row of ``steps.jsonl``, read-only: ``step_id`` 0, ``action``
                ``None``, the planar pose ``x``, ``y`` (metres) and ``yaw`` (radians), the
                geodesic ``distance_to_goal`` (metres, ``inf`` when the goal cannot be
                reached), and the poses of the body and the camera in the simulator's frame
                as tuples (``vlnce_eval.runner.step_poses``; a walking body adds its own).
                Writing to it raises ``TypeError``.
            episode: The id of the episode, its scene file and its folder, where the measure
                may keep files of its own.
        """

    def step(self, step: Mapping[str, Any]) -> None:
        """The episode recorded a step.

        Args:
            step: The step's row of ``steps.jsonl``: as for :meth:`reset`, with the ``action``
                that led to it.
        """

    def gait_frame(self, frame: GaitFrame) -> None:
        """G1 mode only: the body walked for 1/30 s. The pose a walk starts from is not a
        frame: the row that :meth:`reset` is given holds it, as ``body_qpos`` and
        ``world_position``.
        """

    def result(self) -> float:
        """The episode is over: its number. One that is not finite, such as ``nan``, leaves
        the episode out of the summary.
        """
        raise NotImplementedError


def register(measure: type[ExtraMeasure]) -> type[ExtraMeasure]:
    """Class decorator that makes a measure selectable by its ``name``.

    Raises:
        ValueError: The declaration is incomplete, the name is that of a file of the run,
            ``result`` is not defined, ``reset`` or ``gait_frame`` does not take what the
            episode loop passes, or another measure has the name.
    """
    name = getattr(measure, "name", None)
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError(f"{measure.__name__}.name must consist of letters, digits and '_'")
    # Such a measure would own one of the run's entries, as <name>.<suffix> or <name>/.
    if any(entry.split(".")[0] == name for entry in RUN_ENTRIES):
        raise ValueError(f"{measure.__name__}.name is the name of a file of the run: {name!r}")
    if not isinstance(getattr(measure, "unit", None), str):
        raise ValueError(f"{measure.__name__}.unit must be a string")
    if getattr(measure, "combine", None) not in COMBINE:
        raise ValueError(f"{measure.__name__}.combine must be one of {sorted(COMBINE)}")
    if measure.result is ExtraMeasure.result:
        raise ValueError(f"{measure.__name__} must define result()")
    # A measure written for other calls would fail in every episode of a run. The calls are
    # looked up as the loop finds them, on an instance; __init__ is not run for it.
    for call, passed in (("reset", ("step", "episode")), ("gait_frame", ("frame",))):
        try:
            inspect.signature(getattr(object.__new__(measure), call)).bind(*passed)
        except TypeError:
            takes = ", ".join(passed)
            raise ValueError(f"{measure.__name__}.{call} must take ({takes})") from None
    if _REGISTRY.setdefault(name, measure) is not measure:
        raise ValueError(f"another extra measure is registered as {name!r}")
    return measure


def select(names: Sequence[str]) -> list[ExtraMeasure]:
    """A new instance of each named measure, in the given order.

    Raises:
        ValueError: A name is not registered, or is given twice.
    """
    if not names:
        return []
    for module in pkgutil.iter_modules(__path__):
        importlib.import_module(f"{__name__}.{module.name}")
    unknown = sorted(set(names) - set(_REGISTRY))
    if unknown:
        raise ValueError(f"unknown extra measures {unknown}; registered: {sorted(_REGISTRY)}")
    if len(set(names)) != len(names):
        raise ValueError(f"an extra measure is selected twice: {list(names)}")
    return [_REGISTRY[name]() for name in names]


def declarations(names: Sequence[str]) -> dict[str, dict[str, str]]:
    """What ``protocol.json`` records of the selected measures.

    Returns:
        Per name: ``unit``, ``combine`` and ``source_sha256``, one digest over the files that
        define the measure's class and the classes it extends.
    """
    record = {}
    for measure in select(names):
        files = [inspect.getsourcefile(cls) for cls in type(measure).__mro__[:-1]]
        digest = hashlib.sha256()
        for path in dict.fromkeys(files):
            digest.update(Path(path).read_bytes())
        record[measure.name] = {
            "unit": measure.unit,
            "combine": measure.combine,
            "source_sha256": digest.hexdigest(),
        }
    return record


def start(
    measures: Sequence[ExtraMeasure], executor: Any, step: Mapping[str, Any], episode: EpisodeInfo
) -> None:
    """Begin an episode: reset every measure, and have an executor that walks a gait report
    its frames to them.

    Args:
        measures: The measures of the run.
        executor: The body of the episode; one with an ``on_gait_frame`` attribute calls it
            with a :class:`GaitFrame` after every 1/30 s of gait.
        step: The episode's first row of ``steps.jsonl``; the measures get a read-only view.
        episode: What the measures are told of the episode. Its folder is made here when
            there is a measure, which may write into it.
    """
    step = types.MappingProxyType(step)
    if measures:
        episode.out_dir.mkdir(parents=True, exist_ok=True)
    for measure in measures:
        measure.reset(step, episode)
    if hasattr(executor, "on_gait_frame"):
        executor.on_gait_frame = functools.partial(_gait_frame, measures) if measures else None


def step(measures: Sequence[ExtraMeasure], row: Mapping[str, Any]) -> None:
    """The episode recorded a step: give every measure a read-only view of its row of
    ``steps.jsonl``, so that no measure can change the record of the run.
    """
    row = types.MappingProxyType(row)
    for measure in measures:
        measure.step(row)


def _gait_frame(measures: Sequence[ExtraMeasure], frame: GaitFrame) -> None:
    for measure in measures:
        measure.gait_frame(frame)


def results(measures: Sequence[ExtraMeasure]) -> dict[str, float]:
    """The number of the episode that just ended, by measure name."""
    return {measure.name: float(measure.result()) for measure in measures}


def combine_episodes(
    rows: Sequence[Mapping[str, Any]], declared: Mapping[str, Mapping[str, str]]
) -> dict[str, dict[str, Any]]:
    """Each declared measure over the finished episodes, combined by its rule.

    Args:
        rows: The ``metrics.json`` records of the finished episodes.
        declared: The ``extra_measures`` entry of ``protocol.json`` (:func:`declarations`).

    Returns:
        Per name: ``value`` (``None`` when no episode has a finite number), ``unit``,
        ``combine``, and ``episodes``, the count of episodes with a finite number, which are
        the ones combined.
    """
    summary = {}
    for name, declaration in declared.items():
        numbers = [float(row.get("extra_measures", {}).get(name, math.nan)) for row in rows]
        finite = [number for number in numbers if math.isfinite(number)]
        summary[name] = {
            "value": COMBINE[declaration["combine"]](finite) if finite else None,
            "unit": declaration["unit"],
            "combine": declaration["combine"],
            "episodes": len(finite),
        }
    return summary
