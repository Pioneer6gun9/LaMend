#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Evaluating CH-SIMS Best (configs/sims/eval.yaml) ==="
PYTHONPATH=src python -m lamend.evaluate --eval_yaml configs/sims/eval.yaml --seeds 1111 --structured --out_tag sims_best_protocol

echo "=== Evaluating CMU-MOSI Best (configs/mosi/eval.yaml) ==="
PYTHONPATH=src python -m lamend.evaluate --eval_yaml configs/mosi/eval.yaml --seeds 1111 --out_tag mosi_best_protocol

echo "=== Evaluating CMU-MOSEI (configs/mosei/main.yaml) ==="
PYTHONPATH=src python -m lamend.evaluate --config configs/mosei/main.yaml --mode protocol --seeds 1111 --out_tag mosei_main_protocol
