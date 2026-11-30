#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Stop a policy server started by start_policy_server.sh.
#
# Reads <log-dir>/policy_server_<port>.pid, sends SIGTERM, waits up to --grace-s seconds for the
# process to leave, then SIGKILLs it. Without a pid file, or with a stale one (its process is gone
# or is not a policy server on this port, which happens when the log dir is shared storage and the
# pid was written on another node), this user's interpreters running "-m vlnce_eval.policy.server"
# with "--port <port>" are stopped instead.
#
# Usage: stop_policy_server.sh [--port N] [--log-dir DIR] [--grace-s N]
#
# --log-dir defaults to the start script's, ${TMPDIR:-/tmp}/vlnce_policy_server_<port>.

set -euo pipefail

PORT=8765
LOG_DIR=""
GRACE_S=30

usage() {
  sed -n '4,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --log-dir) LOG_DIR="$2"; shift 2 ;;
    --grace-s) GRACE_S="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[stop-policy-server] unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
[[ "$PORT" =~ ^[0-9]+$ ]] || { echo "[stop-policy-server] --port must be an integer" >&2; exit 2; }
[[ "$GRACE_S" =~ ^[0-9]+$ ]] || { echo "[stop-policy-server] --grace-s must be an integer" >&2; exit 2; }
LOG_DIR="${LOG_DIR:-${TMPDIR:-/tmp}/vlnce_policy_server_$PORT}"

PID_FILE="$LOG_DIR/policy_server_$PORT.pid"

is_policy_server_pid() {
  local pid="$1" args
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  args="$(ps -o args= -p "$pid" 2>/dev/null)" || return 1
  [[ "$args" =~ ^[^[:space:]]*python[^[:space:]]*[[:space:]]+-m[[:space:]]+vlnce_eval\.policy\.server[[:space:]] ]] \
    && [[ "$args" =~ (^|[[:space:]])--port[[:space:]]+"$PORT"([[:space:]]|$) ]]
}

PIDS=()
if [[ -f "$PID_FILE" ]] && is_policy_server_pid "$(cat "$PID_FILE")"; then
  PIDS+=("$(cat "$PID_FILE")")
else
  [[ -f "$PID_FILE" ]] && echo "[stop-policy-server] $PID_FILE is stale (pid $(cat "$PID_FILE") is not a policy server on port $PORT)"
  # pgrep -f matches the whole command line (an interpreter running the server module, so a
  # shell whose command text merely mentions it is not matched); -u limits it to this user.
  mapfile -t PIDS < <(pgrep -u "$(id -u)" -f "^[^ ]*python[^ ]* -m vlnce_eval\.policy\.server .*--port $PORT( |$)" || true)
fi

if [[ ${#PIDS[@]} -eq 0 ]]; then
  echo "[stop-policy-server] no server found for port $PORT (no live pid in $PID_FILE, no matching process)"
  rm -f "$PID_FILE"
  exit 0
fi

stop_one() {
  local pid="$1"
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "[stop-policy-server] pid $pid is not running"
    return 0
  fi
  kill -TERM "$pid" 2>/dev/null || true
  local waited=0
  while kill -0 "$pid" 2>/dev/null && [[ $waited -lt $GRACE_S ]]; do
    sleep 1
    waited=$((waited + 1))
  done
  if kill -0 "$pid" 2>/dev/null; then
    echo "[stop-policy-server] pid $pid still alive after ${GRACE_S}s; sending SIGKILL"
    kill -KILL "$pid" 2>/dev/null || true
    sleep 1
  fi
  echo "[stop-policy-server] pid $pid stopped"
}

for pid in "${PIDS[@]}"; do
  stop_one "$pid"
done
rm -f "$PID_FILE"
