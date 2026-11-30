#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run the VLN-CE evaluation on this machine. A shard runs its simulator on one GPU and, with
# --policy model, its policy server on the next one; --share-gpu puts both on one GPU.
#
# scripts/launch_eval.sh --task r2r|rxr [--policy model|oracle] [--mode benchmark|g1 [--physics [--scene-collision]]]
#   [--num-episodes N|all] [--episodes "id id ..."] [--episodes-file FILE] [--shards N]
#   [--split val_unseen] [--measures NAME,NAME] [--share-gpu] [--dump-frames N] [--save-frames]
#   [--tag NAME] [--resume RUN_DIR] [--dry-run]
#
# By default 20 episodes spread evenly over the split are evaluated, on one shard: a quick
# check of a model. --num-episodes all is the whole split, which a score of the split needs;
# --episodes names the episodes instead. --episodes-file names them in a file, the ids
# separated by white space or line breaks: the way to name more ids than one argument of a
# command line holds (128 KiB on most Linux machines). The run keeps the ids in
# episode_ids.txt of its directory, so --resume does not read the file again.
# The runner fixes the protocol: up to eight history frames, at most four actions per
# prediction, and step caps of 200 (R2R) / 300 (RxR). --mode benchmark is the official discrete
# agent; --mode g1 walks a G1 with the SONIC planner's gait instead, kinematically by default.
# --physics simulates that G1 in MuJoCo, the SONIC controller tracking the gait. README.md,
# "Protocol", lists where --mode benchmark departs from the official VLN-CE protocol.
# --measures adds extra measures to the nine official ones, by name (README.md, "Extra
# measures"); none is recorded by default, and an unknown name stops the launch.
# --dump-frames N writes the frames the policy was given for the first N predictions of an
# episode. --save-frames writes the frame of every step of every episode, the first included,
# as episodes/<id>/frames/step_<4 digits>.png, without loss (README.md, "Poses and frames of a
# run").
# The run stays in the foreground and uses the first GPUs of the machine: shard k has GPUs 2k
# and 2k+1, or GPU k alone when it needs one (the oracle, or --share-gpu).
# --dry-run prints run.env and job.sh without writing or starting anything. It needs the
# required variables set, but it does not look into the data root and starts no interpreter,
# so it also works on a machine without the data. It reads the file of --episodes-file, to
# count the ids.
# --resume keeps the evaluation/model identity, shard count and Habitat setup, and
# skips completed episodes. It rejects a run that is still active, and a checkpoint in which
# a file the model is loaded from has changed (README.md, "If a run fails").
#
# Required environment: HABITAT_PYTHON (an interpreter with habitat-sim 0.2.4, habitat-lab
# 0.2.4, fastdtw and this repository's rendering library, a2e_robotics_rendering),
# VLNCE_DATA_ROOT (holds datasets/ and scene_datasets/), VLNCE_OUTPUT_ROOT (where a new run
# directory is created), and with --policy model VLNCE_POLICY_CHECKPOINT, and with --mode g1
# VLNCE_SONIC_WEIGHTS (the directory of the SONIC weights) and the SONIC source in
# third_party/sonic (README.md, "Setup", step 4).
# Optional: VLNCE_SERVER_PYTHON (an interpreter with alpamayo2_edge_robotics installed, default
# the repository's .venv), VLNCE_GL_SHIM (a script that puts the GLVND libraries libEGL.so.1,
# libOpenGL.so.0 and libGL.so.1 on LD_LIBRARY_PATH; it is sourced where ldconfig does not list
# all three, see README.md, "Setup"), VLNCE_POLICY_SEED_BASE (default 0), VLNCE_PORT_BASE (the
# policy server of shard k listens on that port plus k; default 18000).
# The launch stops with status 2, before anything is written, when one of its checks fails:
# an option, the episode file of the split under VLNCE_DATA_ROOT, the simulator, OpenCV and the
# rendering library in HABITAT_PYTHON, the measure names, the ports of the policy servers, the
# number of GPUs that nvidia-smi lists. Without nvidia-smi the GPUs are not counted: the launch
# says so and goes on. When the checks have passed it creates the run directory and prints
# "[vlnce] run_dir=<directory>" as its first line on standard output.
# TERM or INT stops each runner and server before aggregation. A crashed runner is
# restarted up to three times; every shard records its final exit status, and a shard that
# failed says where its output is and how that ends (README.md, "If a run fails").
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
declare -A given=()
[[ -n "${VLNCE_DATA_ROOT+x}" ]] && given[data_root]="$VLNCE_DATA_ROOT"
[[ -n "${HABITAT_PYTHON+x}" ]] && given[habitat_python]="$HABITAT_PYTHON"
[[ -n "${VLNCE_GL_SHIM+x}" ]] && given[gl_shim]="$VLNCE_GL_SHIM"
VLNCE_OUTPUT_ROOT="${VLNCE_OUTPUT_ROOT:-}"
VLNCE_DATA_ROOT="${VLNCE_DATA_ROOT:-}"
HABITAT_PYTHON="${HABITAT_PYTHON:-}"
VLNCE_GL_SHIM="${VLNCE_GL_SHIM:-}"
DEFAULT_SEED_BASE=0
# Symlinks are kept: the environment's python is a link to a base interpreter, which run by its
# own path has none of the environment's packages.
DEFAULT_SERVER_PYTHON="$(realpath -m -s "$PKG_ROOT/../../.venv/bin/python")"
DEFAULT_NUM_EPISODES=20
SERVER_HEALTH_TIMEOUT_S=1800
PORT_BASE=18000
RUNNER_ATTEMPTS=3
EXIT_SHARD_ABORTED=4
# Lines of a failed shard's output that the run quotes.
FAILURE_LINES=12
# Where a run directory keeps the ids of --episodes-file.
EPISODE_IDS_FILE=episode_ids.txt

fatal() { echo "[vlnce] FATAL: $*" >&2; exit 2; }
value_of() { (($# >= 2)) && [[ "$2" != --* ]] || fatal "$1 needs a value"; echo "$2"; }

tag=""
resume=""
dry_run=0
declare -A launch_given=()
while (($#)); do
  case "$1" in
    --task|--policy|--mode|--split|--episodes|--episodes-file|--num-episodes|--dump-frames|--shards|--measures)
      key="${1#--}"; key="${key//-/_}"; given[$key]="$(value_of "$@")"; shift 2 ;;
    --physics) given[physics]=1; shift ;;
    --scene-collision) given[scene_collision]=1; shift ;;
    --save-frames) given[save_frames]=1; shift ;;
    --share-gpu) launch_given[share_gpu]=1; shift ;;
    --tag) tag="$(value_of "$@")"; shift 2 ;;
    --resume) resume="$(value_of "$@")"; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    -h|--help) awk 'NR > 3 && !/^#/ {exit} NR > 3 {print}' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) fatal "unknown option $1" ;;
  esac
done
[[ -z "${given[episodes_file]+x}" || -n "${given[episodes_file]}" ]] || fatal "--episodes-file needs the name of a file"
# Recorded as an absolute path, so that --resume knows the file from any directory.
[[ -z "${given[episodes_file]-}" ]] || given[episodes_file]="$(realpath -m -s "${given[episodes_file]}")"
# Serving settings arrive through the environment; an exported value counts as given.
[[ -n "${VLNCE_SERVER_PYTHON:-}" ]] && launch_given[server_python]="$VLNCE_SERVER_PYTHON"
[[ -n "${VLNCE_SONIC_WEIGHTS:-}" ]] && launch_given[sonic_weights]="$VLNCE_SONIC_WEIGHTS"
[[ -n "${VLNCE_PORT_BASE:-}" ]] && launch_given[port_base]="$VLNCE_PORT_BASE"
declare -A identity_given=()
[[ -n "${VLNCE_POLICY_CHECKPOINT:-}" ]] && identity_given[checkpoint]="$VLNCE_POLICY_CHECKPOINT"
[[ -n "${VLNCE_POLICY_SEED_BASE:-}" ]] && identity_given[seed_base]="$VLNCE_POLICY_SEED_BASE"

# Protocol settings define the numbers and are frozen by the first attempt; launch settings may be
# changed on a resume; identity settings name the model and must match the recorded run.
settings=(task policy mode physics scene_collision split episodes episodes_file num_episodes dump_frames save_frames shards measures data_root habitat_python gl_shim)
launch_settings=(server_python share_gpu sonic_weights)
identity_settings=(checkpoint seed_base)
declare -A value=([task]="" [policy]=model [mode]=benchmark [physics]=0 [scene_collision]=0 [split]=val_unseen [episodes]="" [episodes_file]="" [num_episodes]=""
  [dump_frames]=0 [save_frames]=0 [shards]=1 [measures]="" [server_python]="$DEFAULT_SERVER_PYTHON" [share_gpu]=0 [sonic_weights]="" [checkpoint]="" [seed_base]=""
  [data_root]="$VLNCE_DATA_ROOT" [habitat_python]="$HABITAT_PYTHON" [gl_shim]="$VLNCE_GL_SHIM")
declare -A recorded=()
launch_settings+=(port_base)
value[port_base]="$PORT_BASE"
if [[ -n "$resume" ]]; then
  run_dir="$(realpath -m "$resume")"
  [[ -f "$run_dir/run.env" ]] || fatal "--resume: $run_dir has no run.env"
  while IFS='=' read -r key val; do
    [[ -n "$key" ]] || continue
    val="${val#\"}"
    recorded[$key]="${val%\"}"
  done <"$run_dir/run.env"
  [[ -n "${recorded[attempt]-}" ]] || fatal "--resume: $run_dir/run.env is not a run record of this launcher"
  for key in "${settings[@]}"; do
    if [[ -n "${given[$key]+x}" && "${given[$key]}" != "${recorded[$key]-}" ]]; then
      fatal "--resume: $key '${given[$key]}' contradicts the run's '${recorded[$key]-}' ($run_dir/run.env)"
    fi
    value[$key]="${recorded[$key]-${value[$key]}}"
  done
  for key in "${launch_settings[@]}"; do
    value[$key]="${launch_given[$key]-${recorded[$key]-${value[$key]}}}"
  done
  for key in "${identity_settings[@]}"; do
    if [[ -n "${identity_given[$key]+x}" && -n "${recorded[$key]-}" && "${identity_given[$key]}" != "${recorded[$key]}" ]]; then
      fatal "--resume: $key '${identity_given[$key]}' differs from the run's '${recorded[$key]}'; the model identity of a run cannot change"
    fi
    value[$key]="${recorded[$key]:-${identity_given[$key]-}}"
  done
else
  for key in "${!given[@]}"; do value[$key]="${given[$key]}"; done
  for key in "${!launch_given[@]}"; do value[$key]="${launch_given[$key]}"; done
  for key in "${!identity_given[@]}"; do value[$key]="${identity_given[$key]}"; done
fi
task="${value[task]}"
policy="${value[policy]}"
mode="${value[mode]}"
physics="${value[physics]}"
scene_collision="${value[scene_collision]}"
split="${value[split]}"
episodes="${value[episodes]}"
episodes_file="${value[episodes_file]}"
num_episodes="${value[num_episodes]}"
dump_frames="${value[dump_frames]}"
save_frames="${value[save_frames]}"
shards="${value[shards]}"
measures="${value[measures]}"
server_python="${value[server_python]}"
share_gpu="${value[share_gpu]}"
sonic_weights="${value[sonic_weights]}"
port_base="${value[port_base]}"
checkpoint="${value[checkpoint]}"
seed_base="${value[seed_base]:-$DEFAULT_SEED_BASE}"
VLNCE_DATA_ROOT="${value[data_root]}"
HABITAT_PYTHON="${value[habitat_python]}"
VLNCE_GL_SHIM="${value[gl_shim]}"

[[ -n "$task" ]] || fatal "--task is required (r2r, rxr)"
[[ "$task" =~ ^(r2r|rxr)$ ]] || fatal "--task must be r2r or rxr"
# Episode counts of the evaluated splits (RxR: guide role, en-US + en-IN).
case "$task/$split" in
  r2r/val_unseen) expected=1839 ;;
  r2r/val_seen) expected=778 ;;
  rxr/val_unseen) expected=3669 ;;
  rxr/val_seen) expected=2255 ;;
  *) expected="" ;;
esac
[[ "$policy" =~ ^(model|oracle)$ ]] || fatal "--policy must be model or oracle"
[[ "$mode" =~ ^(benchmark|g1)$ ]] || fatal "--mode must be benchmark or g1"
[[ "$physics" != 1 || "$mode" == g1 ]] || fatal "--physics applies only to --mode g1"
[[ "$scene_collision" != 1 || "$physics" == 1 ]] || fatal "--scene-collision requires --mode g1 --physics"
# The body as run directories name it.
body="$mode"
[[ "$physics" == 1 ]] && body="${mode}_physics"
[[ "$scene_collision" == 1 ]] && body="${body}_scene_collision"
[[ -n "$VLNCE_DATA_ROOT" ]] || fatal "VLNCE_DATA_ROOT is required: the directory holding datasets/ and scene_datasets/"
[[ -x "$HABITAT_PYTHON" ]] || fatal "HABITAT_PYTHON must name a Python interpreter with habitat-sim 0.2.4, habitat-lab 0.2.4 and fastdtw; '$HABITAT_PYTHON' is not executable"
[[ "$shards" =~ ^[1-8]$ ]] || fatal "--shards must be 1..8"
# The policy server of shard k listens on port_base + k. The digits are written out because a
# range like [0-9] matches other characters too in some locales.
if ! [[ "$port_base" =~ ^[123456789][0123456789]{3,4}$ ]] || ((port_base < 1024 || port_base + shards - 1 > 65535)); then
  fatal "VLNCE_PORT_BASE '$port_base' is not a port the policy servers can start from: shard k listens on that port plus k, so with $shards shards it must be an integer from 1024 to $((65536 - shards))"
fi
# A model run keeps the renderer and the model on separate GPUs unless told to share one.
gpus_per_shard=1
[[ "$policy" == model && "$share_gpu" != 1 ]] && gpus_per_shard=2
[[ "$dump_frames" =~ ^[0-9]+$ ]] || fatal "--dump-frames must be an integer"
[[ -z "$measures" || "$measures" =~ ^[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*$ ]] || fatal "--measures takes names of letters, digits and '_', separated by commas"
[[ -z "$tag" || "$tag" =~ ^[A-Za-z0-9._-]+$ ]] || fatal "--tag may contain letters, digits, '.', '_' and '-' only"
[[ -z "$tag" || -z "$resume" ]] || fatal "--tag names a new run directory and cannot be combined with --resume"
[[ "$seed_base" =~ ^[0-9]+$ ]] || fatal "VLNCE_POLICY_SEED_BASE must be a non-negative integer"
if [[ -n "$episodes_file" ]]; then
  [[ -z "$episodes" && -z "$num_episodes" ]] || fatal "--episodes-file names the episodes and cannot be combined with --episodes or --num-episodes"
  # A resumed run reads the ids that its first launch kept in the run directory.
  ids_source="$episodes_file"
  [[ -z "$resume" ]] || ids_source="$run_dir/$EPISODE_IDS_FILE"
  [[ -f "$ids_source" && -r "$ids_source" ]] || fatal "--episodes-file: $ids_source is not a readable file"
  # Other bytes would be split here and by the runner in different ways.
  ! LC_ALL=C grep -qa '[^[:print:][:space:]]' "$ids_source" || fatal "--episodes-file: $ids_source holds bytes that are not plain ASCII text; the ids are ASCII, separated by white space or line breaks"
  # Each id once, one per line. The ids never pass through a command line.
  episode_ids_text() { tr -s '[:space:]' '\n' <"$ids_source" | awk 'NF && !seen[$0]++'; }
  expected=$(episode_ids_text | wc -l)
  ((expected > 0)) || fatal "--episodes-file: $ids_source holds no episode id"
elif [[ -n "$episodes" ]]; then
  [[ -z "$num_episodes" ]] || fatal "--episodes names the episodes and cannot be combined with --num-episodes"
  read -ra episode_ids <<<"$episodes"
  expected=$(printf '%s\n' "${episode_ids[@]}" | sort -u | wc -l)
else
  num_episodes="${num_episodes:-$DEFAULT_NUM_EPISODES}"
  [[ "$num_episodes" =~ ^([1-9][0-9]*|all)$ ]] || fatal "--num-episodes must be a positive integer or 'all'"
  [[ -n "$expected" ]] || fatal "no episode count for $task/$split; pass --episodes"
  if [[ "$num_episodes" != all ]] && ((num_episodes < expected)); then expected=$num_episodes; fi
fi
if [[ "$policy" == model && ! -x "$PKG_ROOT/scripts/start_policy_server.sh" ]]; then
  if ((dry_run)); then
    echo "[vlnce] WARNING: scripts/start_policy_server.sh is missing or not executable" >&2
  else
    fatal "scripts/start_policy_server.sh is missing or not executable (needed for --policy model)"
  fi
fi
# A dry run only warns, so the job script can be inspected before the serving interpreter exists.
if [[ "$policy" == model && ! -x "$server_python" ]]; then
  message="--policy model needs an interpreter with alpamayo2_edge_robotics installed: build the environment of the repository root (its README.md, \"Setup\") or set VLNCE_SERVER_PYTHON; '$server_python' is not executable"
  if ((dry_run)); then
    echo "[vlnce] WARNING: $message" >&2
  else
    fatal "$message"
  fi
fi

# The walking body needs the SONIC weights and the pinned SONIC source. A dry run only warns.
if [[ "$mode" == g1 ]]; then
  message=""
  weights=(planner_sonic.onnx)
  [[ "$physics" == 1 ]] && weights+=(model_encoder.onnx model_decoder.onnx)
  for weight in "${weights[@]}"; do
    [[ -f "$sonic_weights/$weight" ]] || message="VLNCE_SONIC_WEIGHTS is required with --mode g1: the directory holding ${weights[*]}; '$sonic_weights/$weight' is not a file"
  done
  [[ -f "$PKG_ROOT/third_party/sonic/gear_sonic_deploy/g1/g1_29dof.xml" ]] || message="--mode g1 needs the SONIC source in third_party/sonic (README.md, \"Setup\", step 4)"
  if [[ -n "$message" ]]; then
    if ((dry_run)); then
      echo "[vlnce] WARNING: $message" >&2
    else
      fatal "$message"
    fi
  fi
else
  sonic_weights=""
fi

# The checkpoint and the digest of its configuration, so run.env names the model and a resume
# can be checked against it. There is no default model.
checkpoint_config_sha256=""
if [[ "$policy" == model ]]; then
  [[ -n "$checkpoint" ]] || fatal "VLNCE_POLICY_CHECKPOINT is required with --policy model: the model directory (config.json, processor, tokenizer, safetensors)"
  [[ -f "$checkpoint/config.json" ]] || fatal "checkpoint $checkpoint has no config.json"
  checkpoint_config_sha256="$(sha256sum "$checkpoint/config.json" | cut -d' ' -f1)"
  if [[ -n "$resume" ]]; then
    [[ "${recorded[checkpoint_config_sha256]-}" == "$checkpoint_config_sha256" ]] || fatal "--resume: checkpoint_config_sha256 changed; the checkpoint identity of a run cannot change"
  fi
else
  checkpoint=""
fi

git_short="$(git -C "$PKG_ROOT" rev-parse --short HEAD 2>/dev/null || echo nogit)"
attempt=1
previous_attempt=0
if [[ -n "$resume" ]]; then
  # Attempt n's logs live in attempt-n/ once attempt n+1 starts.
  previous_attempt="${recorded[attempt]}"
  attempt=$((previous_attempt + 1))
  # The previous attempt must be over, or two processes would roll out the same episodes.
  if [[ -e "$run_dir/run.lock" ]]; then
    (flock -n 9) 9<"$run_dir/run.lock" || fatal "--resume: the evaluation in $run_dir is still running"
  fi
else
  [[ -n "$VLNCE_OUTPUT_ROOT" ]] || fatal "VLNCE_OUTPUT_ROOT is required: the directory in which run directories are created"
  run_dir="$VLNCE_OUTPUT_ROOT/$(date -u +%Y%m%dT%H%M%S.%NZ)_${task}_${split}_${policy}_${body}_${git_short}${tag:+_$tag}"
fi

run_env_text() {
  cat <<EOF
task=$task
policy=$policy
mode=$mode
physics=$physics
scene_collision=$scene_collision
split=$split
episodes="$episodes"
num_episodes=$num_episodes
dump_frames=$dump_frames
shards=$shards
expected=$expected
tag=$tag
attempt=$attempt
git_short=$git_short
pkg_root=$PKG_ROOT
data_root=$VLNCE_DATA_ROOT
habitat_python=$HABITAT_PYTHON
gl_shim=$VLNCE_GL_SHIM
server_python=$server_python
share_gpu=$share_gpu
sonic_weights=$sonic_weights
port_base=$port_base
checkpoint=$checkpoint
checkpoint_config_sha256=$checkpoint_config_sha256
seed_base=$seed_base
EOF
  # Written only when measures are selected: a run without them keeps the record it had
  # before they existed. The same holds for the frames of every step and for a file of ids.
  [[ -z "$measures" ]] || echo "measures=$measures"
  [[ "$save_frames" != 1 ]] || echo "save_frames=1"
  [[ -z "$episodes_file" ]] || echo "episodes_file=$episodes_file"
}

server_url_flag=""
# Single quotes on purpose: $url is expanded later by the job script, per shard.
# shellcheck disable=SC2016
[[ "$policy" == model ]] && server_url_flag='--server-url "$url"'
episodes_flag=""
[[ -n "$episodes" ]] && episodes_flag="--episodes \"$episodes\""
# The runner reads the ids that the run keeps: run_dir is expanded later, by the job script.
[[ -n "$episodes_file" ]] && episodes_flag="--episodes-file \"\$run_dir/$EPISODE_IDS_FILE\""
[[ "$num_episodes" =~ ^[0-9]+$ ]] && episodes_flag="--num-episodes $num_episodes"
sonic_flag=""
[[ "$mode" == g1 ]] && sonic_flag="--sonic-weights \"$sonic_weights\""
[[ "$physics" == 1 ]] && sonic_flag+=" --physics"
[[ "$scene_collision" == 1 ]] && sonic_flag+=" --scene-collision"
measures_flag=""
[[ -n "$measures" ]] && measures_flag=" --measures $measures"
save_frames_flag=""
[[ "$save_frames" == 1 ]] && save_frames_flag=" --save-frames"
# The server start command: the foreground form of start_policy_server.sh (stays attached, prints
# the URL once /health is ready, stops the server on SIGTERM). Its own health wait equals the job
# script's. A fresh bind receipt prevents another server on the same port from satisfying this
# launch's readiness check.
server_cmd="\"$PKG_ROOT/scripts/start_policy_server.sh\" \$server_gpu \$port --log-dir \"\$run_dir/_server\" --wait-s $SERVER_HEALTH_TIMEOUT_S \\
        --checkpoint \"$checkpoint\" --seed-base $seed_base --python \"$server_python\""

# The per-shard policy server (model runs only): started in the background, waited for on
# /health, stopped when the shard's runner exits. Emitted into the job script by job_script.
server_block() {
  cat <<EOF
    server_gpu=\$((sim_gpu + $((gpus_per_shard - 1))))
    rm -f "\$run_dir/_server/policy_server_\$port.ready.json"
    $server_cmd > "\$run_dir/server-shard-\$k.out" 2>&1 &
    server=\$!
    deadline=\$((SECONDS + $SERVER_HEALTH_TIMEOUT_S))
    until [[ -f "\$run_dir/_server/policy_server_\$port.ready.json" ]] && curl -sf -o /dev/null -m 2 "\$url/health"; do
      if ! kill -0 \$server 2>/dev/null; then
        # The start script may hand the server to a daemon and exit 0; a non-zero exit is a failure.
        wait \$server; server_rc=\$?
        ((server_rc == 0)) || { echo "[vlnce] shard \$k: start_policy_server.sh exited \$server_rc" >&2; exit 3; }
        server=""
      fi
      ((SECONDS < deadline)) || { echo "[vlnce] shard \$k: policy server not healthy after $SERVER_HEALTH_TIMEOUT_S s" >&2; stop_server; exit 3; }
      if [[ -e "\$stop_marker" ]] || ((shard_signalled)); then
        echo "[vlnce] shard \$k: stop requested while waiting for the policy server" >&2; stop_server; exit 5
      fi
      sleep 3
    done
EOF
}

# Whether ldconfig lists the three GLVND libraries the simulator environment loads (README.md,
# "Setup", step 1). Where it does not, the script VLNCE_GL_SHIM names is sourced. ldconfig is
# also looked for in /sbin and /usr/sbin, which the PATH of a shell may lack. The launcher's
# own check and the job script both use this definition.
gl_libraries_listed() {
  local listed library
  listed="$(PATH="$PATH:/sbin:/usr/sbin" ldconfig -p 2>/dev/null)"
  for library in libEGL.so.1 libOpenGL.so.0 libGL.so.1; do
    [[ "$listed" == *"$library"* ]] || return 1
  done
}

# Each shard owns a bind receipt; a port occupied by another run fails server startup.
job_script() {
  cat <<EOF
#!/usr/bin/env bash
# Written by scripts/launch_eval.sh: attempt $attempt of this run directory.
set -uo pipefail
cd "$PKG_ROOT"
export PYTHONPATH="$PKG_ROOT\${PYTHONPATH:+:\$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/tmp
# habitat-sim renders through EGL and loads the GLVND libraries libEGL.so.1 and libOpenGL.so.0;
# OpenCV, which habitat-lab imports, loads libGL.so.1. Where ldconfig does not list all three,
# the script VLNCE_GL_SHIM named at launch supplies them. The launcher has checked that the
# simulator and OpenCV import this way. The script is sourced as at a prompt, where it may read
# a variable that is not set.
$(declare -f gl_libraries_listed)
if [[ -n "$VLNCE_GL_SHIM" ]] && ! gl_libraries_listed; then
  set +u
  source "$VLNCE_GL_SHIM"
  set -u
fi
run_dir="$run_dir"
exec 9>"\$run_dir/run.lock"
flock -n 9 || { echo "[vlnce] FATAL: another evaluation owns \$run_dir" >&2; exit 2; }
stop_marker="\$run_dir/stop_requested"
rm -f "\$stop_marker"
echo "[vlnce] run on \$(hostname): $task $split $policy $mode shards=$shards attempt=$attempt run_dir=\$run_dir"
pids=()
signal_seen=""
# INT and TERM end the shards early: the marker stops a shard that has no runner yet, and TERM
# to each shard subshell ends its runner (the subshell then stops its own server and records the
# runner's exit code); the script goes on to the aggregation, so an interrupted run still leaves
# summary.json (complete: false).
on_signal() {
  signal_seen="\$1"
  echo "[vlnce] \$(date -u +%Y-%m-%dT%H:%M:%SZ) \$1 received: stopping shards, then aggregating" >&2
  touch "\$stop_marker"
  for pid in "\${pids[@]}"; do kill -TERM "\$pid" 2>/dev/null; done
}
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
# Stop a shard's policy server: TERM the server process itself (it exits and removes its pid
# file), then the start script that holds it.
stop_server() {
  [[ -n "\$server" ]] || return 0
  local pidfile="\$run_dir/_server/policy_server_\$port.pid" waited=0
  [[ -f "\$pidfile" ]] && kill -TERM "\$(cat "\$pidfile")" 2>/dev/null
  while kill -0 "\$server" 2>/dev/null && ((waited < 20)); do sleep 1; waited=\$((waited + 1)); done
  kill -TERM "\$server" 2>/dev/null
  wait "\$server" 2>/dev/null
  server=""
}
# Wait for one shard subshell; a trapped signal interrupts wait, so wait again while it lives.
wait_shard() {
  local pid="\$1" rc
  while kill -0 "\$pid" 2>/dev/null; do
    wait "\$pid"; rc=\$?
    ((rc == 127)) && break
  done
}
# Say why a shard failed: where its output is and how that ends. A shard whose policy server
# did not come up has not started its runner, so the server's output is shown. Nothing is said
# of a run that a signal stopped.
explain_shard() {
  local out="\$run_dir/shard-\$1.out"
  [[ -f "\$out" ]] || out="\$run_dir/server-shard-\$1.out"
  [[ -z "\$signal_seen" && -f "\$out" ]] || return 0
  echo "[vlnce] shard \$1 failed with status \$2; its output, \$out, ends with:" >&2
  tail -n $FAILURE_LINES "\$out" | sed 's/^/[vlnce]   /' >&2
}
for ((k = 0; k < $shards; k++)); do
  (
    # The exit code of the shard is the runner's last one; it is recorded whatever ends the shard.
    trap 'echo \$? > "\$run_dir/shard-\$k.rc"' EXIT
    # TERM (from the script's own signal handler) ends the runner, whose exit code is then
    # recorded, and keeps the shard from starting another one.
    shard_signalled=0
    runner=""
    on_shard_term() {
      shard_signalled=1
      [[ -n "\$runner" ]] && kill -TERM "\$runner" 2>/dev/null
    }
    trap on_shard_term TERM
    port=\$(($port_base + k))
    url="http://127.0.0.1:\$port"
    sim_gpu=\$((k * $gpus_per_shard))
    server=""
$(if [[ "$policy" == model ]]; then server_block; fi)
    if [[ -e "\$stop_marker" ]] || ((shard_signalled)); then
      echo "[vlnce] shard \$k: stop requested before the runner started" >&2; stop_server; exit 5
    fi
    # A runner that dies with any code other than 0 (every pending episode attempted) or
    # $EXIT_SHARD_ABORTED (it gave up on purpose) is started again against the same server, up to
    # $RUNNER_ATTEMPTS attempts; finished episodes are skipped, so it continues where it died.
    rc=0
    : > "\$run_dir/shard-\$k.out"
    for ((runner_attempt = 1; runner_attempt <= $RUNNER_ATTEMPTS; runner_attempt++)); do
      echo "[vlnce] \$(date -u +%Y-%m-%dT%H:%M:%SZ) shard \$k: runner attempt \$runner_attempt of $RUNNER_ATTEMPTS" >> "\$run_dir/shard-\$k.out"
      "$HABITAT_PYTHON" -u -m vlnce_eval.runner.cli --task "$task" --split "$split" --mode "$mode" $sonic_flag \\
        --policy "$policy" $server_url_flag --shard "\$k/$shards" --out "\$run_dir" --data-root "$VLNCE_DATA_ROOT" \\
        --dump-frames $dump_frames --gpu \$sim_gpu --attempt $attempt \\
        $episodes_flag$measures_flag$save_frames_flag >> "\$run_dir/shard-\$k.out" 2>&1 &
      runner=\$!
      wait "\$runner"; rc=\$?
      # A trapped TERM interrupts wait; wait again while the runner lives to get its own code.
      while kill -0 "\$runner" 2>/dev/null; do wait "\$runner"; rc=\$?; done
      runner=""
      echo "[vlnce] \$(date -u +%Y-%m-%dT%H:%M:%SZ) shard \$k: runner attempt \$runner_attempt exited \$rc" >> "\$run_dir/shard-\$k.out"
      if ((rc == 0 || rc == $EXIT_SHARD_ABORTED || shard_signalled)) || [[ -e "\$stop_marker" ]]; then
        break
      fi
      ((runner_attempt < $RUNNER_ATTEMPTS)) && echo "[vlnce] shard \$k: runner exited \$rc on attempt \$runner_attempt; restarting against the same server" >&2
    done
    stop_server
    exit \$rc
  ) &
  pids+=(\$!)
done
rc=0
codes=""
for ((k = 0; k < $shards; k++)); do
  wait_shard "\${pids[k]}"
  shard_rc="\$(cat "\$run_dir/shard-\$k.rc" 2>/dev/null || echo unknown)"
  codes+="\$shard_rc "
  [[ "\$shard_rc" == 0 ]] || { rc=1; explain_shard "\$k" "\$shard_rc"; }
done
echo "[vlnce] shard exit codes: \$codes"
# --task lets the summary be written even when no shard got as far as protocol.json.
"$HABITAT_PYTHON" -m vlnce_eval.runner.aggregate "\$run_dir" --expected-episodes $expected --task "$task" || rc=1
echo "[vlnce] \$(date -u +%Y-%m-%dT%H:%M:%SZ) run done: signal=\${signal_seen:-none} exit=\$rc"
exit \$rc
EOF
}

# A dry run names the run directory a launch would create and prints its job. It makes none
# of the checks below, so it prints the job of a machine without the data too.
if ((dry_run)); then
  echo "[vlnce] run_dir=$run_dir"
  echo "[vlnce] dry run: nothing written, nothing started"
  [[ -n "$resume" ]] && echo "[vlnce] resume: attempt $attempt; the logs of attempt $previous_attempt would move to $run_dir/attempt-$previous_attempt"
  echo "[vlnce] run.env:"
  run_env_text
  echo "[vlnce] job.sh:"
  job_script
  exit 0
fi

# The checks below stop the launch before a run directory exists and a policy server loads.
# The launch names its run directory when all of them have passed.
# The episode file of the split must be where the runner will read it.
case "$task" in
  r2r) episode_file="$VLNCE_DATA_ROOT/datasets/R2R_VLNCE_v1-3_preprocessed/$split/$split.json.gz" ;;
  rxr) episode_file="$VLNCE_DATA_ROOT/datasets/RxR_VLNCE_v0/$split/${split}_guide.json.gz" ;;
esac
[[ -f "$episode_file" ]] || fatal "VLNCE_DATA_ROOT '$VLNCE_DATA_ROOT' does not provide the $task episodes of $split: $episode_file is missing or cannot be read (README.md, \"Setup\", step 2)"

# The simulator and OpenCV, which habitat-lab imports, must import in HABITAT_PYTHON as the job
# script will run it: with the script VLNCE_GL_SHIM names sourced where ldconfig does not list
# the three GLVND libraries. The simulator loads libEGL.so.1 and libOpenGL.so.0 and OpenCV
# loads libGL.so.1, so an import fails on a machine that lacks one.
refusal="$(
  {
    if [[ -n "$VLNCE_GL_SHIM" ]] && ! gl_libraries_listed; then
      # Sourced as at a prompt, where the script may read a variable that is not set.
      set +u
      # shellcheck disable=SC1090
      source "$VLNCE_GL_SHIM"
      set -u
    fi
    PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 "$HABITAT_PYTHON" -c '
import sys
try:
    import habitat_sim, cv2
except ImportError as error:
    sys.exit(str(error))
'
  } 2>&1
)" || fatal "HABITAT_PYTHON cannot import habitat_sim and cv2 ($refusal); see README.md, \"Setup\", step 1: it builds that environment, which loads the GLVND libraries libEGL.so.1, libOpenGL.so.0 and libGL.so.1; they are installed on the machine or supplied by a script named in VLNCE_GL_SHIM"

# The runner imports this repository's rendering library, which is not installed with
# vlnce-eval.
rendering_dir="$(realpath -m "$PKG_ROOT/../../rendering")"
refusal="$(PYTHONPATH="$PKG_ROOT${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 "$HABITAT_PYTHON" -c '
import sys
try:
    import a2e_robotics_rendering.habitat
except ImportError as error:
    sys.exit(str(error))
' 2>&1)" || fatal "HABITAT_PYTHON cannot import a2e_robotics_rendering ($refusal); install the rendering library into that environment: pip install -e \"$rendering_dir\""

# A measure name the runner would refuse stops the launch here, before a run directory exists
# and a policy server loads. A launch without measures starts no interpreter for this.
if [[ -n "$measures" ]]; then
  refusal="$(PYTHONPATH="$PKG_ROOT${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 "$HABITAT_PYTHON" -c '
import sys
from vlnce_eval.runner import extra_measures
try:
    extra_measures.select(sys.argv[1].split(","))
except ValueError as error:
    sys.exit(str(error))
' "$measures" 2>&1)" || fatal "--measures $measures: $refusal"
fi

# A port that something listens on would fail the policy server of its shard only after the run
# directory exists. A port taken after this check is caught by the server's bind receipt.
if [[ "$policy" == model ]]; then
  for ((k = 0; k < shards; k++)); do
    port=$((port_base + k))
    # bash makes the connection itself; it is closed when the subshell ends. Two in a row: one
    # connection to a free port may be given that port as its own and so reach itself.
    if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null && (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
      fatal "port $port, on which the policy server of shard $k would listen, is in use on this machine; set VLNCE_PORT_BASE to a port other than $port_base: shard k listens on that port plus k"
    fi
  done
fi

# Stop before anything is written when the machine has fewer GPUs than the layout needs.
# Without nvidia-smi they are not counted: the launch says so and goes on.
if command -v nvidia-smi >/dev/null 2>&1; then
  gpus_needed=$((shards * gpus_per_shard))
  gpus_found="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)" || gpus_found=0
  if ((gpus_found < gpus_needed)); then
    hint="lower --shards"
    ((gpus_per_shard == 2)) && hint+=", or pass --share-gpu to run a shard's server and simulator on one GPU"
    fatal "$shards shards need $gpus_needed GPUs and this machine has $gpus_found; $hint"
  fi
else
  echo "[vlnce] WARNING: nvidia-smi was not found: $shards shards need $((shards * gpus_per_shard)) GPUs, and the GPUs of this machine were not counted" >&2
fi

if [[ -z "$resume" ]]; then
  mkdir -p "$VLNCE_OUTPUT_ROOT"
  mkdir "$run_dir"
  [[ -z "$episodes_file" ]] || episode_ids_text >"$run_dir/$EPISODE_IDS_FILE"
else
  archive="$run_dir/attempt-$previous_attempt"
  [[ ! -e "$archive" ]] || fatal "--resume: $archive exists already"
fi
# Every check has passed and the directory exists.
echo "[vlnce] run_dir=$run_dir"
if [[ -n "$resume" ]]; then
  # Keep the previous attempt's logs, run.env and shard records; the new attempt truncates them otherwise.
  mkdir "$archive"
  for f in run.env job.sh run.log summary.md summary.json stop_requested shard-*.out shard-*.rc shard-*.error.json server-shard-*.out; do
    for g in "$run_dir"/$f; do
      [[ -e "$g" ]] && mv "$g" "$archive/"
    done
  done
  echo "[vlnce] attempt $attempt; previous logs moved to $archive"
fi
run_env_text >"$run_dir/run.env"
job_script >"$run_dir/job.sh"
chmod +x "$run_dir/job.sh"
exec bash "$run_dir/job.sh" > >(tee -a "$run_dir/run.log") 2>&1
