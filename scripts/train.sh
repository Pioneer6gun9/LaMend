#!/usr/bin/env bash
set -euo pipefail
CONFIG="${1:-configs/sims/main.yaml}"
GPU="${2:-0}"
shift 2 || true

cd "$(dirname "$0")/.."
for SEED in 1111 1112 1113; do
    CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH=src python -m lamend.train --config "$CONFIG" --seed "$SEED" "$@"
done
