#!/usr/bin/env bash
# Run the unmodified batch ingestion in one isolated copy, logging every
# model response through hooks/sitecustomize.py (no code is changed).
# Usage: PYTHON_CMD=<python> setup_run.sh first, then run_replay.sh <run_dir>
RUN="$1"
HERE="$(cd "$(dirname "$0")" && pwd)"
export PYTHON_CMD="${PYTHON_CMD:-python}"
export PYTHONPATH="$HERE/hooks"
export REPLAY_LOG="$RUN/calls.jsonl"
export REPLAY_BACKEND="$RUN/backend"
export PYTHONIOENCODING=utf-8
cd "$RUN/backend"
date -Iseconds > ../started.txt
node run_bulk_ingest.js > ../console.txt 2> ../console_err.txt
echo "exit=$?" >> ../started.txt; date -Iseconds >> ../started.txt
