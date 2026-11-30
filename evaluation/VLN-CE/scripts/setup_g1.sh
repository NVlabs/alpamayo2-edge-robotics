#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Prepare what the G1 evaluation needs: the SONIC source and weights, and the collision body.
set -euo pipefail
evaluation=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${HABITAT_PYTHON:?Set the simulator interpreter}"
export PYTHONPATH="$evaluation${PYTHONPATH:+:$PYTHONPATH}"
"$HABITAT_PYTHON" -m pip install -e "${evaluation}[g1,metrics]"

checkout() {
  local destination=$1 url=$2 revision=$3 tree=$4
  mkdir -p "$destination"
  [[ -d "$destination/.git" ]] || git -C "$destination" init
  git -C "$destination" remote get-url origin >/dev/null 2>&1 || git -C "$destination" remote add origin "$url"
  # Cone mode keeps the files at the root of the repository, the license among them; git older
  # than 2.37 does not choose it by itself. Set again on every run, which repairs such a checkout.
  GIT_LFS_SKIP_SMUDGE=1 git -C "$destination" sparse-checkout init --cone
  GIT_LFS_SKIP_SMUDGE=1 git -C "$destination" sparse-checkout set "$tree"
  [[ ! -f "$destination/.g1-assets-ready" ]] || return 0
  if ! git -C "$destination" cat-file -e "$revision^{commit}" 2>/dev/null; then
    git -C "$destination" -c http.version=HTTP/1.1 fetch --depth 1 origin "$revision"
  fi
  GIT_LFS_SKIP_SMUDGE=1 git -C "$destination" checkout --detach "$revision"
  (
    limit=$(ulimit -Sn)
    if [[ $limit == unlimited || $limit -gt 512 ]]; then ulimit -Sn 512; fi
    timeout --kill-after=30s 15m git -C "$destination" \
      -c lfs.concurrenttransfers=2 -c lfs.activitytimeout=60 \
      lfs pull --include="$tree/meshes/**" --exclude=''
  )
  touch "$destination/.g1-assets-ready"
}
checkout "$evaluation/third_party/sonic" https://github.com/NVlabs/GR00T-WholeBodyControl.git \
  124d74a1d2e0a9f55db211f69a2f691e55456c19 gear_sonic_deploy/g1
weights="${VLNCE_SONIC_WEIGHTS:-${VLNCE_DATA_ROOT:?Set the data root or VLNCE_SONIC_WEIGHTS}/sonic_weights}"
mkdir -p "$weights"
while read -r checksum filename; do
  if [[ ! -f "$weights/$filename" ]]; then
    curl --fail --location --silent --show-error --retry 3 --continue-at - \
      --output "$weights/$filename.part" \
      "https://huggingface.co/nvidia/GEAR-SONIC/resolve/6733128a3d8a523b1418b06bca3cdf61c8b0987f/$filename"
    printf '%s  %s\n' "$checksum" "$weights/$filename.part" | sha256sum --check -
    mv "$weights/$filename.part" "$weights/$filename"
  fi
done < "$evaluation/vlnce_eval/configs/sonic_weights.sha256"
(cd "$weights" && sha256sum --check "$evaluation/vlnce_eval/configs/sonic_weights.sha256")

body="$evaluation/assets/g1_collision"
if [[ ! -f "$body/.ready" || ! -s "$body/collision_body.xml" ]]; then
  checkout "$evaluation/assets/unitree_ros" https://github.com/unitreerobotics/unitree_ros.git \
    157ff950351e5f535e03c5d85a16b7d594b3dbcc robots/g1_description
  "$HABITAT_PYTHON" -m vlnce_eval.g1.build_collision_body \
    --urdf "$evaluation/assets/unitree_ros/robots/g1_description/g1_29dof_rev_1_0.urdf" --out "$body"
  [[ -s "$body/collision_body.xml" ]] || { echo "Collision body generation produced no XML." >&2; exit 1; }
  touch "$body/.ready"
fi
echo 'G1 evaluation assets are ready.'
