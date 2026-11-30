# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the run keeps in the folder of an episode, ``episodes/<id>`` of a run directory.

This module imports nothing, so that every other module of the runner can take the names
from here.
"""

DONE_MARKER = ".done"
METRICS_FILE = "metrics.json"
STEPS_FILE = "steps.jsonl"
DECISIONS_FILE = "decisions.jsonl"
FRAMES_DIR = "frames"
ERROR_FILE = "error.json"

RUN_ENTRIES = (DONE_MARKER, METRICS_FILE, STEPS_FILE, DECISIONS_FILE, FRAMES_DIR, ERROR_FILE)
"""Every file and folder of the run in the folder of an episode. An extra measure cannot have
a name that would make one of them its own (``vlnce_eval.runner.extra_measures``)."""
