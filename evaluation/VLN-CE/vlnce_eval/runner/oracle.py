# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shortest-path follower oracle for checking the VLN-CE execution loop."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from vlnce_eval.runner.adapter import MAX_ACTIONS

ACTION_NAMES = {0: "stop", 1: "move_forward", 2: "turn_left", 3: "turn_right"}
ORACLE_HORIZON = 8


class ShortestPathOracle:
    """Plan four follower actions without advancing task metrics or rendering."""

    def __init__(self, env):
        # Imported here so that this module loads without Habitat.
        from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower

        self.env = env
        self.follower = ShortestPathFollower(
            env.sim, goal_radius=1.0, return_one_hot=False, stop_on_error=False
        )

    def infer(self, frames, frame_indices, instruction, episode_id, request_index):
        """Return cumulative (8, 3) poses and restore the simulator's agent state.

        A goal with no navmesh path leaves nothing to follow: the chunk holds no motion, which
        stops the episode where it is.
        """
        chunk = np.zeros((ORACLE_HORIZON, 3), dtype=np.float32)
        if self.env.metrics()["ne_unreachable"]:
            return SimpleNamespace(chunk=chunk, seed=None, timings={}, sequence_length=None)
        agent = self.env.sim.get_agent(0)
        initial_state = agent.get_state()
        initial_pose = self.env.agent_pose()
        cos_yaw, sin_yaw = math.cos(initial_pose.yaw), math.sin(initial_pose.yaw)
        filled = 0
        try:
            for _ in range(MAX_ACTIONS):
                action = self.follower.get_next_action(self.env.goal_position)
                if action is None or int(action) not in ACTION_NAMES:
                    raise RuntimeError(f"oracle could not select an action: {action}")
                if int(action) == 0:
                    break
                # Agent.act collision-filters motion without task steps or rendering.
                agent.act(int(action))
                pose = self.env.agent_pose()
                dx, dy = pose.x - initial_pose.x, pose.y - initial_pose.y
                yaw = (pose.yaw - initial_pose.yaw + np.pi) % (2 * np.pi) - np.pi
                chunk[filled] = (cos_yaw * dx + sin_yaw * dy, -sin_yaw * dx + cos_yaw * dy, yaw)
                filled += 1
        finally:
            agent.set_state(initial_state, reset_sensors=False, infer_sensor_states=False)
        if filled:
            chunk[filled:] = chunk[filled - 1]
        return SimpleNamespace(chunk=chunk, seed=None, timings={}, sequence_length=None)
