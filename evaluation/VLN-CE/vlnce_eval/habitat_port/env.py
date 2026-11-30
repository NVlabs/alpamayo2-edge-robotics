# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One habitat process of the VLN-CE evaluation: a thin wrapper over ``habitat.Env``.

``VlnceEnv`` builds the dataset from a composed config (applying its ``episodes_allowed``), owns
one ``habitat.Env`` (one simulator, about 1 GB of GPU memory, a 15 s scene load whenever the
scene changes), and exposes what an evaluation loop needs: ``reset`` by episode id, ``step`` by
action name, ``episode_over``, the official metrics with string episode ids, the agent pose
in a planar z-up frame, and the pose of the camera in the simulator's own frame.

Frame convention. habitat is y-up and the agent at the identity rotation looks along ``-z``;
``turn_left`` rotates about ``+y``. The planar frame is ``X = x_h``, ``Y = -z_h``, ``Z = y_h``
(right-handed) with ``yaw = atan2(-forward_z, forward_x)``, the heading of the forward vector:
``pi / 2`` at the identity rotation, increasing on ``turn_left`` (counter-clockwise about
``+Z``). It is a world frame; relative poses between steps are the caller's business.

Unreachable goals. When no navmesh path joins start and goal, habitat's ``distance_to_goal`` is
``inf``, ``success`` and ``oracle_success`` are 0, ``oracle_navigation_error`` is ``inf`` and
``spl`` is ``NaN`` (``0 * inf / inf``); the official code averages these as they are, which is
undefined. :func:`apply_unreachable_rule` is the rule used here: the episode counts as a
failure, ``spl`` becomes 0, ``distance_to_goal`` stays ``inf`` and ``ne_unreachable`` is set so
an aggregator averages NE over the finite episodes only and reports how many it excluded.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import habitat
import numpy as np
import quaternion
from a2e_robotics_rendering.habitat import RGB_SENSOR, read_camera_pose, set_camera_pose
from habitat.core.registry import registry
from habitat.core.simulator import Observations
from habitat.datasets import make_dataset
from habitat.tasks.nav.nav import SimulatorTaskAction
from habitat.tasks.vln.vln import VLNEpisode
from habitat.utils.geometry_utils import quaternion_rotate_vector
from omegaconf import DictConfig

from vlnce_eval.habitat_port.config import BODY_POSE_ACTION
from vlnce_eval.habitat_port.datasets import ALL_EPISODES_MASK, select_episodes

_HABITAT_FORWARD = np.array([0.0, 0.0, -1.0])
_PLANAR_TO_HABITAT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


@registry.register_task_action
class BodyPoseAction(SimulatorTaskAction):
    """Place the body and its camera at given poses; the task's measures see it as one step."""

    def step(self, *args: Any, position, rotation, camera_position, camera_rotation, **kwargs: Any):
        # The call that also places the camera when frames are rendered from pose episodes.
        set_camera_pose(self._sim, position, rotation, camera_position, camera_rotation, RGB_SENSOR)
        return self._sim.get_observations_at()


@dataclass(frozen=True)
class AgentPose:
    """Agent position and heading in the planar z-up world frame."""

    x: float
    y: float
    yaw: float


def planar_pose(position: Sequence[float], rotation: Any) -> AgentPose:
    """Convert a habitat agent state (y-up position, ``quaternion.quaternion`` rotation) to the
    planar z-up frame described in the module docstring.
    """
    forward = quaternion_rotate_vector(rotation, _HABITAT_FORWARD)
    yaw = math.atan2(-float(forward[2]), float(forward[0]))
    return AgentPose(x=float(position[0]), y=-float(position[2]), yaw=yaw)


def apply_unreachable_rule(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of per-episode metrics ready for aggregation.

    ``ne_unreachable`` is ``True`` when ``distance_to_goal`` is not finite (no navmesh path to
    the goal). ``spl`` is set to 0 for such an episode (habitat yields ``NaN`` there) and
    whenever it is ``NaN``; every other value, ``distance_to_goal`` included, is left as it is.
    """
    out = dict(metrics)
    unreachable = not math.isfinite(float(out["distance_to_goal"]))
    out["ne_unreachable"] = unreachable
    if unreachable or math.isnan(float(out["spl"])):
        out["spl"] = 0.0
    return out


class VlnceEnv:
    """A ``habitat.Env`` on the episodes a composed config selects.

    Args:
        config: Output of :func:`vlnce_eval.habitat_port.config.build_config` (or any habitat
            config whose dataset node may carry ``episodes_allowed``).

    Raises:
        ValueError: An allowed episode id is not in the split, ids are duplicated, or no episode
            is left.
    """

    def __init__(self, config: DictConfig) -> None:
        dataset_cfg = config.habitat.dataset
        dataset = make_dataset(dataset_cfg.type, config=dataset_cfg)
        allowed = list(dataset_cfg.get("episodes_allowed", [ALL_EPISODES_MASK]))
        episodes = select_episodes(dataset.episodes, allowed)
        if ALL_EPISODES_MASK not in allowed:
            loaded = {str(episode.episode_id) for episode in episodes}
            missing = sorted(set(map(str, allowed)) - loaded)
            if missing:
                raise ValueError(
                    f"{len(missing)} allowed episode id(s) are not in {dataset_cfg.type} "
                    f"{dataset_cfg.split}: {missing[:10]}"
                )
        if not episodes:
            raise ValueError("no episodes selected")
        self._episodes: dict[str, VLNEpisode] = {}
        for episode in episodes:
            key = str(episode.episode_id)
            if key in self._episodes:
                raise ValueError(f"duplicate episode id {key!r}")
            self._episodes[key] = episode
        dataset.episodes = episodes
        self._scenes_dir = str(dataset_cfg.scenes_dir)
        self._env = habitat.Env(config=config, dataset=dataset)
        self._action_names: tuple[str, ...] = tuple(self._env.task.actions.keys())

    # ------------------------------------------------------------------ static facts
    @property
    def sim(self) -> Any:
        return self._env.sim

    @property
    def episode_ids(self) -> tuple[str, ...]:
        """String ids of the selected episodes in dataset (file) order."""
        return tuple(self._episodes)

    def episode(self, episode_id: str | int) -> VLNEpisode:
        try:
            return self._episodes[str(episode_id)]
        except KeyError:
            raise ValueError(f"episode {episode_id!r} is not among the selected episodes") from None

    # ------------------------------------------------------------------ episode flow
    def reset(self, episode_id: str | int) -> Observations:
        """Start the episode ``episode_id`` and return its first observations.

        Raises:
            ValueError: Unknown ``episode_id``.
        """
        self._env.current_episode = self.episode(episode_id)
        return self._env.reset()

    def step(self, action: str) -> Observations:
        """Take one discrete action by name and return the observations after it.

        Raises:
            ValueError: ``action`` is not an action of the task.
            RuntimeError: The episode is over (STOP taken or step cap reached).
        """
        if action not in self._action_names:
            raise ValueError(f"unknown action {action!r}; this task has {self._action_names}")
        if self._env.episode_over:
            raise RuntimeError("the episode is over; call reset() before stepping")
        return self._env.step(action)

    @property
    def episode_over(self) -> bool:
        return self._env.episode_over

    @property
    def is_stop_called(self) -> bool:
        return bool(getattr(self._env.task, "is_stop_called", False))

    @property
    def current_episode(self) -> VLNEpisode:
        return self._env.current_episode

    @property
    def instruction_text(self) -> str:
        return str(self.current_episode.instruction.instruction_text)

    @property
    def goal_position(self) -> np.ndarray:
        return np.asarray(self.current_episode.goals[0].position, dtype=np.float64)

    @property
    def scene_file(self) -> str:
        """Path of the current episode's scene file below the scene folder, which is
        ``scene_datasets`` of the data root.
        """
        return os.path.relpath(str(self.current_episode.scene_id), self._scenes_dir)

    @property
    def scene_path(self) -> str:
        """Absolute path of the current episode's scene file, which the simulator loads: the
        scene folder with :attr:`scene_file`. Links in the path are kept.
        """
        return str(Path(str(self.current_episode.scene_id)).absolute())

    # ------------------------------------------------------------------ readings
    def metrics(self) -> dict[str, Any]:
        """The measures of the current episode as floats, plus ``episode_id``, ``scene``,
        ``is_stop_called``, ``episode_over`` and ``ne_unreachable``.

        Valid after ``reset`` and after every ``step``; at ``episode_over`` these are the
        episode's final metrics with :func:`apply_unreachable_rule` applied.
        """
        episode = self.current_episode
        out: dict[str, Any] = {
            "episode_id": str(episode.episode_id),
            "scene": Path(episode.scene_id).stem,
        }
        for key, value in self._env.get_metrics().items():
            out[key] = float(value)
        out = apply_unreachable_rule(out)
        out["is_stop_called"] = self.is_stop_called
        out["episode_over"] = bool(self._env.episode_over)
        return out

    def refresh_pose_metrics(self) -> None:
        """Refresh a physical startup placement without resetting SPL or taking an action."""
        for name, measure in self._env.task.measurements.measures.items():
            if name != "steps_taken":
                measure.update_metric(
                    episode=self.current_episode, task=self._env.task, action=None
                )

    def agent_pose(self) -> AgentPose:
        state = self._env.sim.get_agent_state()
        return planar_pose(state.position, state.rotation)

    def camera_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Where the camera of the last observation is, read back from the simulator.

        Returns:
            The position ``(3,)`` in Habitat's frame (y up, metres) and the rotation ``(4,)``,
            a unit quaternion ``[x, y, z, w]``; the camera looks along its own ``-z`` with
            ``+y`` up. The values are the simulator's, in single precision, and the sign of
            the quaternion is its choice. A rotation the simulator holds further than 1e-6
            from unit length is scaled to it, so that the pose fits a pose episode.
        """
        return read_camera_pose(self._env.sim, RGB_SENSOR)

    # ------------------------------------------------------------------ a body the caller moves
    def feet(self) -> np.ndarray:
        """Habitat position of the body on the ground."""
        return np.asarray(self._env.sim.get_agent_state().position, dtype=np.float32)

    def try_step(self, feet: np.ndarray, x: float, y: float) -> np.ndarray:
        """Where the scene lets the body go from ``feet`` towards the planar point ``(x, y)``.

        The navmesh keeps the body on the ground and slides it along obstacles, so the result
        differs from the target when something is in the way.
        """
        target = np.array([x, feet[1], -y], dtype=np.float32)
        return np.asarray(self._env.sim.pathfinder.try_step(feet, target), dtype=np.float32)

    def place(
        self, feet: np.ndarray, yaw: float, camera_position: np.ndarray, camera_rotation: np.ndarray
    ) -> Observations:
        """Put the body at ``feet`` facing ``yaw`` and render from the given camera pose.

        Needs a config built with a ``body_camera``. Counts as one step of the episode.

        Args:
            feet: Habitat position on the ground, from :meth:`feet` or :meth:`try_step`.
            yaw: Heading in the planar frame.
            camera_position: Planar ``(x, y)`` and height above the ground, metres.
            camera_rotation: ``(3, 3)`` with the camera's forward, left and up directions as
                columns, in the planar z-up frame.
        """
        if self._env.episode_over:
            raise RuntimeError("the episode is over; call reset() before placing the body")
        arguments = self._body_pose(feet, yaw, camera_position, camera_rotation)
        return self._env.step({"action": BODY_POSE_ACTION, "action_args": arguments})

    def view(
        self, feet: np.ndarray, yaw: float, camera_position: np.ndarray, camera_rotation: np.ndarray
    ) -> Observations:
        """Render from a body pose like :meth:`place`, without taking a step of the episode."""
        arguments = self._body_pose(feet, yaw, camera_position, camera_rotation)
        return self._env.task.actions[BODY_POSE_ACTION].step(**arguments)

    @staticmethod
    def _body_pose(
        feet: np.ndarray, yaw: float, camera_position: np.ndarray, camera_rotation: np.ndarray
    ) -> dict[str, Any]:
        """The body and camera poses in Habitat's frame, as the body-pose action takes them."""
        x, y, height = (float(v) for v in camera_position)
        forward, left, up = np.asarray(camera_rotation, dtype=np.float64).T
        # Habitat cameras look along their -z with +y up and +x to the right.
        basis = _PLANAR_TO_HABITAT @ np.column_stack([-left, up, -forward])
        return {
            "position": np.asarray(feet, dtype=np.float32),
            "rotation": quaternion.from_rotation_vector([0.0, yaw - math.pi / 2.0, 0.0]),
            "camera_position": np.array([x, feet[1] + height, -y], dtype=np.float32),
            "camera_rotation": quaternion.from_rotation_matrix(basis),
        }

    # ------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        self._env.close()

    def __enter__(self) -> VlnceEnv:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
