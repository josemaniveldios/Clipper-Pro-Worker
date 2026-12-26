#!/usr/bin/env bash
set -euo pipefail

if [ -d "venv" ]; then
  source venv/bin/activate
elif [ -d ".venv" ]; then
  source .venv/bin/activate
fi

exec python3 clipper_worker.py worker "$@"
