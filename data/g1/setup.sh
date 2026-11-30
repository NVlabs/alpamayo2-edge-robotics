#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Prepare the G1 sample: the rendering library, a check of scenes and episodes, and the robot assets.
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
evaluation="$project/evaluation/VLN-CE"
tools="$project/data/g1/g1_tools.py"
: "${VLNCE_DATA_ROOT:?Set the directory containing scene_datasets and datasets}" "${HABITAT_PYTHON:?Set the simulator interpreter}"
export PYTHONPATH="$evaluation:$project/rendering${PYTHONPATH:+:$PYTHONPATH}"
"$HABITAT_PYTHON" -m pip install -e "${project}/rendering[io]" imageio-ffmpeg
if [[ -f "$VLNCE_DATA_ROOT/downloads/mp3d/v1/tasks/mp3d_habitat.zip" ]]; then
  python3 "$tools" unpack-scenes "$VLNCE_DATA_ROOT"
fi
python3 "$tools" check-data "$VLNCE_DATA_ROOT"
bash "$evaluation/scripts/setup_g1.sh"
echo 'G1 assets are ready.'
