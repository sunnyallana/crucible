#!/usr/bin/env bash
# scripts/run-studio.sh
#
# Linux/macOS twin of run-studio.ps1 — boots the full Crucible
# dev stack: builds the Rust workspace, sets up + starts the
# Python trainer worker in the background, sets up the Studio
# (npm install on first run), auto-loads all five committed
# sample documents via VITE_AUTOLOAD, runs `npm run tauri dev`
# in the foreground.
#
# Stops the trainer worker on Ctrl-C / exit.

set -euo pipefail

WORKER_PORT="${WORKER_PORT:-50051}"
SKIP_WORKER="${SKIP_WORKER:-0}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

require_tool() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "error: missing required tool: $1" >&2
    exit 1
  fi
}

echo '== Checking tooling =='
require_tool cargo
require_tool node
require_tool npm
if [[ "$SKIP_WORKER" != "1" ]]; then
  require_tool python3
fi

echo '== Building Rust workspace =='
(cd "$repo_root" && cargo build --workspace)

worker_pid=''

cleanup() {
  if [[ -n "$worker_pid" ]] && kill -0 "$worker_pid" 2>/dev/null; then
    echo ''
    echo "== Stopping trainer worker (pid=$worker_pid) =="
    kill "$worker_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "$SKIP_WORKER" != "1" ]]; then
  worker_dir="$repo_root/workers/trainer"
  generated_stub="$worker_dir/src/crucible_trainer/generated/crucible_trainer_v1_pb2.py"

  if [[ ! -f "$generated_stub" ]]; then
    echo '== Setting up Python trainer (first-run only) =='
    (
      cd "$worker_dir"
      python3 -m pip install --quiet -r requirements-dev.txt
      python3 scripts/generate_stubs.py
      python3 -m pip install --quiet -e .
    )
  fi

  echo "== Starting trainer worker on 127.0.0.1:$WORKER_PORT =="
  worker_log="${TMPDIR:-/tmp}/crucible-trainer-$WORKER_PORT.log"
  : > "$worker_log"
  (cd "$worker_dir" && python3 -m crucible_trainer --bind "127.0.0.1:$WORKER_PORT") \
    >"$worker_log" 2>&1 &
  worker_pid=$!

  ready=0
  for _ in $(seq 1 20); do
    if (echo > "/dev/tcp/127.0.0.1/$WORKER_PORT") 2>/dev/null; then
      ready=1
      break
    fi
    sleep 0.2
  done
  if [[ "$ready" != "1" ]]; then
    cat "$worker_log" || true
    echo "error: trainer worker didn't bind on port $WORKER_PORT within 4s" >&2
    exit 1
  fi
  echo "   trainer pid=$worker_pid, log=$worker_log"
fi

ui_dir="$repo_root/apps/ui"
if [[ ! -d "$ui_dir/node_modules" ]]; then
  echo '== Installing Studio dependencies (first-run only, ~minutes) =='
  (cd "$ui_dir" && npm install)
fi

# Auto-load every committed sample document.
examples="$repo_root/examples"
VITE_AUTOLOAD="$examples/support.audit-pack-rich.json,\
$examples/support.crucible.yaml,\
$examples/support.eval.yaml,\
$examples/support.drift.yaml,\
$examples/support.model.yaml"
export VITE_AUTOLOAD

echo
echo '== Studio booting =='
echo '   Auto-loading 5 sample documents — sidebar lists them.'
echo '   Ctrl-C to stop.'
echo

(cd "$ui_dir" && npm run tauri dev)
