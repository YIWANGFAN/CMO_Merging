#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec "${PYTHON:-python}" "$repo_root/run_multiseed.py" \
    --initial-checkpoint "${INITIAL_CHECKPOINT:?Set INITIAL_CHECKPOINT to the DeepSets initializer}" \
    --runs-root "${RUNS_ROOT:-runs/multiseed}" "$@"
