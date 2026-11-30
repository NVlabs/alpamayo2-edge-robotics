# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cameras, poses and labels for rendering the frames Alpamayo 2 Edge for Robotics is shown.

The modules load with only numpy and pyyaml and run on Python 3.9 and later, so the simulator's
interpreter and the model's can both import them:

- ``conventions``: the world frame, rotations and the evaluation's planar poses.
- ``camera``: the pinhole cameras and how each is mounted.
- ``labels``: which frames of an episode a prompt shows, and the waypoints of a row from the
  poses that follow it.
- ``poses``: the pose episode format, its validator and its files.
- ``render``: the frames of pose episodes, from any renderer, and the command line; encoding
  the frames needs pillow.
- ``lerobot_dataset``: the frames of a LeRobot dataset that holds camera poses and no frames,
  written as the dataset with its frames; needs pyarrow and pillow.
- ``habitat``: a camera in a Habitat scene and a renderer of scene files. Its functions need
  habitat-sim, which is not installed with the library.
"""
