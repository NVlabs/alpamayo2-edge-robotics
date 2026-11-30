#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# shellcheck disable=SC1090,SC2016
set -euo pipefail
if [[ ${1:-} == -h || ${1:-} == --help ]]; then
  echo "Usage: e2e.sh [--smoke] [training overrides]; see data/g1/README.md"
  exit 0
fi
INFERENCE_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
smoke=0
if [[ ${1:-} == --smoke ]]; then smoke=1; shift; fi
for override in "$@"; do
  case $override in
    *model.pretrained_model_name_or_path=*|*data.prepared_dir=*|*paths.output_dir=*|*max_steps=*|*trainer.resume_from_checkpoint=*|*embodiment=*)
      echo "e2e.sh sets ${override%%=*} itself; remove this override." >&2; exit 1 ;;
  esac
done
export BASE_CHECKPOINT="${BASE_CHECKPOINT:-${EDGE_ROBOTICS_MODEL:-}}" \
  VLNCE_SERVER_PYTHON="${VLNCE_SERVER_PYTHON:-$INFERENCE_REPO/.venv/bin/python}"
: "${BASE_CHECKPOINT:?Set EDGE_ROBOTICS_MODEL or BASE_CHECKPOINT}" "${VLNCE_DATA_ROOT:?Set the data root}" \
  "${RECIPE:?Set the recipe module directory}" "${HABITAT_PYTHON:?Set the simulator interpreter}" \
  "${TRAIN_PYTHON:?Set the training interpreter}" "${VLNCE_SERVER_PYTHON:?Set the inference interpreter}"
work="${G1_WORK_DIR:-$INFERENCE_REPO/outputs/g1}"
export VLNCE_SONIC_WEIGHTS="${VLNCE_SONIC_WEIGHTS:-$VLNCE_DATA_ROOT/sonic_weights}"
DATASET="$INFERENCE_REPO/data/g1/dataset"
mkdir -p "$work"
work=$(cd "$work" && pwd)
GPUS=${GPUS:-8}; TRAIN_STEPS=${TRAIN_STEPS:-2000}
micro=4; batch=1024; save=100; tasks=(r2r rxr)
if ((smoke)); then
  GPUS=2; TRAIN_STEPS=20; micro=2; batch=8; save=10; tasks=(r2r)
  work="$work/smoke"
else
  work="$work/full"
fi
export INFERENCE_REPO PATH="${CUDA_HOME:+$CUDA_HOME/bin:}$PATH" \
  PYTHONPATH="$RECIPE/..:$RECIPE/../../src:$INFERENCE_REPO/src:$INFERENCE_REPO/rendering:$INFERENCE_REPO/evaluation/VLN-CE${PYTHONPATH:+:$PYTHONPATH}" \
  VLNCE_POLICY_SEED_BASE=0
if [[ -n ${VLNCE_GL_SHIM:-} ]]; then source "$VLNCE_GL_SHIM"; fi
mkdir -p "$work"
exec 9>"$work/.lock"
flock -n 9 || { echo "Another e2e.sh run is using $work." >&2; exit 1; }
if (exec 3<>/dev/tcp/127.0.0.1/18000) 2>/dev/null; then
  echo 'Port 18000 is occupied; use another node or wait for its evaluation to finish.' >&2
  exit 1
fi
digest() { find -L "$@" -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d ' ' -f 1; }
checkpoint=$(cd "$BASE_CHECKPOINT" && pwd -P)
checkpoint="$checkpoint $(digest "$checkpoint")"
inputs="$(digest "$DATASET") $checkpoint"
inputs="$inputs $(cd "$VLNCE_DATA_ROOT" && pwd -P) $(cd "$VLNCE_SONIC_WEIGHTS" && pwd -P) $(cd "$RECIPE" && pwd -P)"
inputs="$inputs $GPUS $TRAIN_STEPS $micro $batch $save $*"
if [[ -f "$work/.render.done" ]]; then
  [[ "$(<"$work/.inputs")" == "$inputs" ]] || { echo "The inputs or training settings changed; use a new G1_WORK_DIR." >&2; exit 1; }
else
  printf '%s\n' "$inputs" > "$work/.inputs"
fi
for selection in r2r:1326 rxr:2619; do
  roster="$INFERENCE_REPO/evaluation/VLN-CE/vlnce_eval/configs/episodes/g1/${selection%:*}_episodes.txt"
  [[ -f $roster && $(wc -w < "$roster") -eq ${selection#*:} ]] || { echo "Missing or incomplete G1 roster: $roster" >&2; exit 1; }
done
preflight=(--tasks "${tasks[*]}" --out "$work/.eval-preflight" --dry-run)
if ((smoke)); then preflight+=(--limit 20); else preflight+=(--full); fi
train_args=(--config-name sft_indoor "model.pretrained_model_name_or_path=$BASE_CHECKPOINT"
  "data.prepared_dir=$work/prepared" "paths.output_dir=$work/train"
  "global_batch_size=$batch" "trainer.per_device_train_batch_size=$micro"
  "trainer.save_steps=$save" "seed=43")
tools="$INFERENCE_REPO/data/g1/g1_tools.py"
# Train the embodiment that the evaluation asks the checkpoint for. The training reads the name
# from the environment, where neither Hydra nor OmegaConf parses it. The dot keeps the newlines
# a name ends with.
G1_EMBODIMENT=$("$VLNCE_SERVER_PYTHON" "$tools" embodiment "$BASE_CHECKPOINT" && echo .)
export G1_EMBODIMENT=${G1_EMBODIMENT%$'\n'.}
train_args+=("$@" 'embodiment=${oc.env:G1_EMBODIMENT}')
# Hydra resolves the arguments of the collator twice. A name that OmegaConf would interpolate,
# or take for a missing value, is read from the environment in the second pass.
if [[ $G1_EMBODIMENT == *'${'* || $G1_EMBODIMENT == '???' ]]; then
  train_args+=('data.collator.embodiment=\${oc.env:G1_EMBODIMENT}')
fi
GPUS="$GPUS" bash "$INFERENCE_REPO/evaluation/VLN-CE/scripts/eval_g1.sh" "$BASE_CHECKPOINT" "${preflight[@]}"
step() { local marker="$work/.$1.done"; shift; if [[ ! -f $marker ]]; then "$@"; touch "$marker"; fi; }
"$TRAIN_PYTHON" -m alpamayo2edge_robotics_sft.prepare --help | grep -q -- --dataset \
  || { echo "The sample needs a recipe whose prepare takes --dataset; update alpamayo-recipes." >&2; exit 1; }
episodes=(); if ((smoke)); then episodes=(--episodes 20); fi
[[ -f "$work/.render.done" ]] || rm -rf "$work/dataset" "$work"/dataset.rendering-*
step render "$HABITAT_PYTHON" -m a2e_robotics_rendering render-lerobot \
  --dataset "$DATASET" --scenes "$VLNCE_DATA_ROOT/scene_datasets" --out "$work/dataset" \
  --gpus "$(seq -s , 0 $((GPUS - 1)))" "${episodes[@]}"
[[ -f "$work/.prepare.done" ]] || rm -rf "$work/prepared" "$work"/prepared.prepare-*
step prepare "$TRAIN_PYTHON" -m alpamayo2edge_robotics_sft.prepare \
  --dataset "$work/dataset" --out "$work/prepared"
cd "$RECIPE"
train=("$TRAIN_PYTHON" -m torch.distributed.run --standalone --nproc_per_node "$GPUS"
  -m alpamayo2edge_robotics_sft.train "${train_args[@]}")
checkpoints=("$work"/train/checkpoint-*/trainer_state.json)
latest=$(printf '%s\n' "${checkpoints[@]}" | sort -V | tail -n 1)
resume=(); [[ ! -f $latest ]] || resume=("trainer.resume_from_checkpoint=${latest%/trainer_state.json}")
[[ ! -f "$work/train/checkpoint-$TRAIN_STEPS/trainer_state.json" ]] || touch "$work/.train.done"
step train "${train[@]}" "max_steps=$TRAIN_STEPS" "${resume[@]}"
if ((smoke)); then
  [[ ! -f "$work/train/checkpoint-$((TRAIN_STEPS+1))/trainer_state.json" ]] || touch "$work/.resume.done"
  step resume "${train[@]}" "max_steps=$((TRAIN_STEPS+1))" "trainer.resume_from_checkpoint=$work/train/checkpoint-$TRAIN_STEPS"
fi
[[ -f "$work/.export.done" ]] || rm -rf "$work/export"
step export "$TRAIN_PYTHON" -m alpamayo2edge_robotics_sft.export \
  --checkpoint "$work/train/checkpoint-$((TRAIN_STEPS+smoke))" --base "$BASE_CHECKPOINT" --out "$work/export"
if (( !smoke )) && [[ ${TRAIN_ONLY:-0} == 1 ]]; then exit 0; fi
cd "$INFERENCE_REPO"
eval_args=(--tasks "${tasks[*]}" --out "$work/eval")
if ((smoke)); then eval_args+=(--limit 20); else eval_args+=(--full); fi
GPUS="$GPUS" bash evaluation/VLN-CE/scripts/eval_g1.sh "$work/export" "${eval_args[@]}"
