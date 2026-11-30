#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Start the policy server and wait until /health reports ready.
#
# PYTHONPATH is derived from this script's location, so any checkout works. Two forms:
#
#   start_policy_server.sh --checkpoint DIR [--port N] [--gpu N] [--seed-base N]
#                          [--log-dir DIR] [--wait-s N] [--python BIN] [--foreground]
#   start_policy_server.sh <gpu> <port> [same options]
#
# --checkpoint (or VLNCE_POLICY_CHECKPOINT) names the model directory and is required; there is
# no default model. --python (or VLNCE_SERVER_PYTHON) is an interpreter with the
# alpamayo2_edge_robotics package installed; it defaults to the repository's .venv. --log-dir
# defaults to ${TMPDIR:-/tmp}/vlnce_policy_server_<port>, outside the package tree; pass the run
# directory's _server/ for a launched run.
#
# Daemon form (default with options): the server is detached, its stdout/stderr go to
# <log-dir>/policy_server_<port>.log, its pid to <log-dir>/policy_server_<port>.pid; the script
# exits 0 once /health is ready and prints the URL on its last stdout line. Stop it with
# scripts/stop_policy_server.sh --port <port> --log-dir <dir>. A pid file whose process is gone,
# or belongs to another command (the log dir is shared storage, so a pid from another node or
# a finished job can name an unrelated live process here), is ignored and overwritten; only a
# live policy server on this port refuses the start.
#
# Foreground form (positional <gpu> <port>, or --foreground): the server inherits this script's
# stdout/stderr, the script stays attached after printing the URL, forwards SIGTERM/SIGINT/SIGHUP
# to the server and exits with the server's exit code. This is the form for job scripts that
# background the launcher and kill it when the shard is done.
#
# Either form appends one JSON line per request to <log-dir>/policy_requests_<port>.jsonl. On a
# failed start the tail of the server log is printed and the exit code is non-zero.
#
# Environment defaults: VLNCE_POLICY_CHECKPOINT, VLNCE_POLICY_SEED_BASE (the model identity, so
# a daemon started by hand serves the same model as a launched run).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PKG_ROOT/../.." && pwd)"

PORT=8765
GPU=""
CHECKPOINT="${VLNCE_POLICY_CHECKPOINT:-}"
SEED_BASE="${VLNCE_POLICY_SEED_BASE:-0}"
LOG_DIR=""
WAIT_S=900
PYTHON="${VLNCE_SERVER_PYTHON:-$REPO_ROOT/.venv/bin/python}"
FOREGROUND=0

usage() {
  sed -n '4,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

# Positional <gpu> <port> is the job-script form and implies --foreground.
if [[ $# -ge 2 && "$1" =~ ^[0-9]+$ && "$2" =~ ^[0-9]+$ ]]; then
  GPU="$1"
  PORT="$2"
  FOREGROUND=1
  shift 2
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --seed-base) SEED_BASE="$2"; shift 2 ;;
    --log-dir) LOG_DIR="$2"; shift 2 ;;
    --wait-s) WAIT_S="$2"; shift 2 ;;
    --python) PYTHON="$2"; shift 2 ;;
    --foreground) FOREGROUND=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[start-policy-server] unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ "$PORT" =~ ^[0-9]+$ && "$PORT" != "0" ]] || { echo "[start-policy-server] --port must be a positive integer (pid/log names need it)" >&2; exit 2; }
[[ -n "$CHECKPOINT" ]] || { echo "[start-policy-server] --checkpoint DIR (or VLNCE_POLICY_CHECKPOINT) is required: the model directory" >&2; exit 2; }
[[ "$SEED_BASE" =~ ^[0-9]+$ ]] || { echo "[start-policy-server] --seed-base must be a non-negative integer" >&2; exit 2; }
[[ "$WAIT_S" =~ ^[0-9]+$ ]] || { echo "[start-policy-server] --wait-s must be an integer" >&2; exit 2; }
[[ -x "$PYTHON" ]] || { echo "[start-policy-server] python not executable: $PYTHON" >&2; exit 2; }
LOG_DIR="${LOG_DIR:-${TMPDIR:-/tmp}/vlnce_policy_server_$PORT}"

mkdir -p "$LOG_DIR"
PID_FILE="$LOG_DIR/policy_server_$PORT.pid"
LOG_FILE="$LOG_DIR/policy_server_$PORT.log"
READY_FILE="$LOG_DIR/policy_server_$PORT.ready.json"
URL="http://127.0.0.1:$PORT"

# A pid names this port's policy server only if it is alive and its command line says so.
is_policy_server_pid() {
  local pid="$1" args
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  args="$(ps -o args= -p "$pid" 2>/dev/null)" || return 1
  [[ "$args" =~ ^[^[:space:]]*python[^[:space:]]*[[:space:]]+-m[[:space:]]+vlnce_eval\.policy\.server[[:space:]] ]] \
    && [[ "$args" =~ (^|[[:space:]])--port[[:space:]]+"$PORT"([[:space:]]|$) ]]
}

if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE")"
  if is_policy_server_pid "$OLD_PID"; then
    echo "[start-policy-server] a server is already running on port $PORT (pid $OLD_PID, $PID_FILE)" >&2
    exit 2
  fi
  [[ -n "$OLD_PID" ]] && echo "[start-policy-server] ignoring stale pid file $PID_FILE (pid $OLD_PID is not a policy server on port $PORT)"
  rm -f "$PID_FILE"
fi

rm -f "$READY_FILE"

export PYTHONPATH="$PKG_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

CMD=("$PYTHON" -m vlnce_eval.policy.server --port "$PORT" --checkpoint "$CHECKPOINT"
     --seed-base "$SEED_BASE" --log-dir "$LOG_DIR" --ready-file "$READY_FILE")
[[ -n "$GPU" ]] && CMD+=(--gpu "$GPU")

if [[ "$FOREGROUND" == "1" ]]; then
  echo "[start-policy-server] $(date -u +%Y-%m-%dT%H:%M:%SZ) foreground start on $(hostname): $(printf '%q ' "${CMD[@]}")"
  "${CMD[@]}" &
else
  {
    echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) start on $(hostname) ==="
    echo "PYTHONPATH=$PYTHONPATH"
    printf '%q ' "${CMD[@]}"; echo
  } >>"$LOG_FILE"
  nohup "${CMD[@]}" >>"$LOG_FILE" 2>&1 &
fi
SERVER_PID=$!
echo "$SERVER_PID" >"$PID_FILE"
trap '
  kill -TERM "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  rm -f "$PID_FILE"
  exit 143
' TERM INT HUP
echo "[start-policy-server] pid $SERVER_PID, waiting up to ${WAIT_S}s for $URL/health"

report_failure() {
  if [[ "$FOREGROUND" != "1" ]]; then
    echo "[start-policy-server] last server log lines ($LOG_FILE):" >&2
    tail -n 40 "$LOG_FILE" >&2
  fi
  rm -f "$PID_FILE"
}

DEADLINE=$(( $(date +%s) + WAIT_S ))
while :; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[start-policy-server] server exited before becoming ready" >&2
    report_failure
    exit 1
  fi
  if [[ -f "$READY_FILE" ]] && "$PYTHON" -m vlnce_eval.policy.client --url "$URL" health --quiet 2>/dev/null; then
    break
  fi
  if [[ $(date +%s) -ge $DEADLINE ]]; then
    echo "[start-policy-server] not ready after ${WAIT_S}s" >&2
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    report_failure
    exit 1
  fi
  sleep 3
done

echo "[start-policy-server] ready (pid $SERVER_PID)"
echo "$URL"
[[ "$FOREGROUND" == "1" ]] || exit 0

# Stay attached: a signal to this script stops the server, and its exit code becomes ours.
set +e
wait "$SERVER_PID"
RC=$?
while kill -0 "$SERVER_PID" 2>/dev/null; do
  wait "$SERVER_PID"
  RC=$?
done
rm -f "$PID_FILE"
echo "[start-policy-server] server exited with code $RC"
exit "$RC"
