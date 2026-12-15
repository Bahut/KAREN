#!/usr/bin/env bash
# Owner-activated microphone check. Records ONCE for 4 s, predicts locally on CPU, saves nothing.
# Run it yourself:  bash scripts/mic_test.sh      (speak when it prints "recording")
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2
echo "KAREN microphone test: one 4 s recording, processed locally, not saved."
read -r -p "Press Enter to start recording (Ctrl-C to cancel) " _
uv run --extra audio karen audio record --duration 4 --model cnn --device cpu
