# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kinematic Unitree G1 body: the official SONIC planner's gait instead of discrete actions.

A prediction is followed by walking: the planner produces whole-body reference poses, the scene
accepts or stops each small move, and the camera rides on the torso. Nothing here simulates
dynamics; balance, tracking error and falls are outside this body.
"""
