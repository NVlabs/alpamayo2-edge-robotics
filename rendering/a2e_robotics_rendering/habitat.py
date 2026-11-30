# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cameras in a Habitat scene: the one module of the library that uses the simulator.

The evaluation and the rendering of pose episodes put a camera into a scene with the same call,
:func:`set_camera_pose`, and :func:`read_camera_pose` returns the pose the simulator then renders
from. :class:`SceneRenderer` opens a scene file by itself and renders frames from camera poses,
without an episode and without habitat-lab.

habitat-sim is not installed with the library. It is imported when a function here first needs
it, so this module loads without it. Poses are in the world frame of
:mod:`a2e_robotics_rendering.conventions`: Habitat's, y up, metres, and a camera looks along its
own -z with +y up.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from a2e_robotics_rendering.camera import Camera
from a2e_robotics_rendering.conventions import TOLERANCE, normalize_quaternion

RGB_SENSOR = "rgb"
"""Name of the colour sensor, in the evaluation and in :class:`SceneRenderer`."""


def _simulator() -> Any:
    """habitat-sim, imported on first use."""
    try:
        import habitat_sim
    except ImportError as error:
        raise ImportError(
            f"habitat-sim cannot be imported ({error}). It is not a dependency of "
            "a2e-robotics-rendering: use the simulator interpreter of the evaluation"
        ) from error
    return habitat_sim


def _simulator_rotation(rotation: Any) -> Any:
    """A rotation as the simulator takes it: a quaternion object of numpy-quaternion.

    A unit quaternion given as numbers ``[x, y, z, w]`` is converted, with its values as they
    are. Anything else is taken to be such an object already and is returned as it is.
    """
    numbers = isinstance(rotation, (list, tuple)) or (
        isinstance(rotation, np.ndarray) and rotation.dtype.kind in "fiu"
    )
    if not numbers:
        return rotation
    # numpy-quaternion comes with habitat-sim, which stores rotations as its objects.
    import quaternion

    values = np.asarray(rotation, dtype=np.float64)
    if values.shape != (4,) or not abs(np.linalg.norm(values) - 1.0) <= TOLERANCE:
        raise ValueError("A rotation is one unit quaternion [x, y, z, w]")
    x, y, z, w = values.tolist()
    return quaternion.quaternion(w, x, y, z)


def set_camera_pose(
    sim: Any,
    body_position: ArrayLike,
    body_rotation: Any,
    camera_position: ArrayLike,
    camera_rotation: Any,
    sensor: str = RGB_SENSOR,
) -> None:
    """Place the body of the simulator's agent and one of its sensors at world poses.

    The sensor pose is set by itself and is not derived from the body: the simulator then
    renders ``sensor`` from ``camera_position`` and ``camera_rotation``. Nothing is rendered
    here; the caller reads its own observations afterwards.

    A rotation is a unit quaternion ``[x, y, z, w]``, or a quaternion object of
    numpy-quaternion, which the simulator itself uses. No value is changed on the way: position
    arrays and quaternion objects reach the simulator as they are given, and a pose that
    :func:`read_camera_pose` returned as the simulator held it puts the simulator into the
    state it was read from.

    Args:
        sim: A habitat-sim simulator, or the one habitat-lab makes from it.
        body_position: World position of the agent's body, 3 values in metres.
        body_rotation: World rotation of the body.
        camera_position: World position of the camera, 3 values in metres.
        camera_rotation: World rotation of the camera.
        sensor: Name of the sensor to place.

    Raises:
        ImportError: habitat-sim cannot be imported.
        ValueError: A rotation given as numbers is not one unit quaternion.
    """
    habitat_sim = _simulator()
    state = habitat_sim.AgentState(
        position=np.asarray(body_position),
        rotation=_simulator_rotation(body_rotation),
        sensor_states={
            sensor: habitat_sim.SixDOFPose(
                np.asarray(camera_position), _simulator_rotation(camera_rotation)
            )
        },
    )
    sim.get_agent(0).set_state(state, reset_sensors=True, infer_sensor_states=False)


def read_camera_pose(sim: Any, sensor: str = RGB_SENSOR) -> tuple[np.ndarray, np.ndarray]:
    """World pose of the camera the simulator currently renders ``sensor`` from.

    Args:
        sim: A habitat-sim simulator, or the one habitat-lab makes from it.
        sensor: Name of the sensor.

    Returns:
        The position, float64 of shape (3,) in metres, and the rotation ``[x, y, z, w]``,
        float64 of shape (4,). They are the single-precision values the simulator holds, so a
        pose that was set in double precision comes back rounded, and :func:`set_camera_pose`
        with the returned pose gives the simulator the same values again. The sign of the
        rotation is the simulator's choice: compare rotations, not their four values.

        There is one exception. The length of the returned rotation is 1 within the tolerance
        of the pose format, 1e-6, so that the pose can be stored in a pose episode. A rotation
        that the simulator holds further from unit length is scaled to it, and is then not
        the simulator's value. The simulator's own tolerance is wider, so it can hold such a
        rotation: for example a start rotation that an episode file stores with few digits.

    Raises:
        KeyError: The agent has no sensor of this name.
    """
    pose = sim.get_agent(0).get_state().sensor_states[sensor]
    rotation = pose.rotation
    rotation = np.array([rotation.x, rotation.y, rotation.z, rotation.w], dtype=np.float64)
    if abs(np.linalg.norm(rotation) - 1.0) > TOLERANCE:
        rotation = normalize_quaternion(rotation)
    return np.array(pose.position, dtype=np.float64), rotation


class SceneRenderer:
    """Renders colour frames of one scene file from camera poses.

    Opens the scene with a bare habitat-sim simulator: no episode, no habitat-lab, no physics.
    Its one sensor is the ideal pinhole of ``camera``: the raster and the horizontal field of
    view, without noise. The mount of the camera plays no part, because every frame is rendered
    from the pose that is given. Close the renderer after use, or use it in a ``with``
    statement.

    Args:
        scene_path: The scene file, for example the ``.glb`` of a scene the user has.
        camera: Raster and field of view of the frames.
        gpu: Index of the GPU that renders.
        scene_dataset_config: A scene dataset configuration file of habitat-sim, for scenes
            that need one. By default the simulator's default dataset is used.

    Raises:
        FileNotFoundError: The scene file or the configuration file does not exist.
        ImportError: habitat-sim cannot be imported.
    """

    def __init__(
        self,
        scene_path: str | Path,
        camera: Camera,
        gpu: int = 0,
        scene_dataset_config: str | Path | None = None,
    ) -> None:
        self._sim = None
        for path in (scene_path, scene_dataset_config):
            if path is not None and not Path(path).is_file():
                raise FileNotFoundError(f"{path} is not a file")
        habitat_sim = _simulator()
        settings = habitat_sim.SimulatorConfiguration()
        settings.scene_id = str(scene_path)
        settings.gpu_device_id = int(gpu)
        settings.enable_physics = False
        if scene_dataset_config is not None:
            settings.scene_dataset_config_file = str(scene_dataset_config)
        sensor = habitat_sim.CameraSensorSpec()
        sensor.uuid = RGB_SENSOR
        sensor.sensor_type = habitat_sim.SensorType.COLOR
        sensor.resolution = [camera.height, camera.width]
        sensor.hfov = camera.hfov_deg
        # The sensor sits on the agent's body, which render() puts at the camera pose.
        sensor.position = [0.0, 0.0, 0.0]
        sensor.orientation = [0.0, 0.0, 0.0]
        agent = habitat_sim.agent.AgentConfiguration()
        agent.sensor_specifications = [sensor]
        self.camera = camera
        self._sim = habitat_sim.Simulator(habitat_sim.Configuration(settings, [agent]))

    def render(self, camera_position: ArrayLike, camera_rotation: ArrayLike) -> np.ndarray:
        """The frame seen from a camera pose.

        Args:
            camera_position: World position of the camera, 3 values in metres. The simulator
                takes it in single precision.
            camera_rotation: World rotation of the camera, a unit quaternion ``[x, y, z, w]``.

        Returns:
            The RGB frame, uint8 of shape (height, width, 3) of the camera. It is a copy: a
            later call does not change it.

        Raises:
            RuntimeError: The renderer is closed.
            ValueError: The position is not three finite numbers, or the rotation is not one
                unit quaternion.
        """
        if self._sim is None:
            raise RuntimeError("The renderer is closed")
        position = np.asarray(camera_position, dtype=np.float32)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("A camera position is three finite numbers, in metres")
        rotation = _simulator_rotation(np.asarray(camera_rotation, dtype=np.float64))
        set_camera_pose(self._sim, position, rotation, position, rotation, RGB_SENSOR)
        # The simulator returns a view of a buffer with a fourth channel that it draws into
        # again on the next call.
        frame = self._sim.get_sensor_observations()[RGB_SENSOR]
        return np.array(frame[:, :, :3], dtype=np.uint8, order="C")

    def close(self) -> None:
        """Close the simulator. Closing again does nothing."""
        if self._sim is not None:
            self._sim.close()
            self._sim = None

    def __enter__(self) -> SceneRenderer:
        return self

    def __exit__(self, *error: Any) -> None:
        self.close()
