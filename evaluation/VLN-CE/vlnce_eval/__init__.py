# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""VLN-CE evaluation (R2R-CE, RxR-CE) on habitat-lab 0.2.4 for waypoint navigation policies.

Three sub-packages, split across two interpreters because the habitat environment (Python 3.9,
no torch) cannot hold the model:

- ``habitat_port``: the official VLN-CE measures and RxR loader ported to habitat-lab 0.2.4, the
  task configs and the ``VlnceEnv`` wrapper (habitat interpreter).
- ``policy``: the HTTP contract between the evaluation loop and the policy process (wire format,
  client, history selection) and the server that packs the frames and runs the model; the
  server side needs torch, the client side only numpy.
- ``runner``: the evaluation loop (waypoints to actions, STOP rules, oracle self-check,
  per-episode records, aggregation, one-shard CLI) and the export of a run's poses, run in
  the habitat interpreter. Its modules ``launch`` and ``read_run``, which start a run from
  Python and read a finished one, need neither the simulator nor the model and run under
  either interpreter.

The habitat interpreter also needs ``a2e_robotics_rendering``, the rendering library of this
repository: the camera is placed and read through it, and a run records its poses in that
library's format.
"""
