#!/usr/bin/env bash
# Run a carp CLI command on the allocated node, sharing the GPUs held by serve.sh.
# Torch work (head training, graph building) uses GPU1 next to the embedding server.
#   bash scripts/h100/run.sh eval --assistant-adapter difftod ...
set -euo pipefail
source "$(dirname "$0")/env.sh"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
exec srun --jobid="$CARP_JOB_ID" --overlap --ntasks=1 --cpus-per-task="${CARP_CPUS:-16}" \
  --gres=gpu:nvidia_h100_80gb_hbm3:2 \
  env PYTHONPATH="$ROOT/src" CUDA_VISIBLE_DEVICES="${CARP_TORCH_GPU:-1}" PATH="$(dirname "$CARP_PYTHON"):$PATH" \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "$CARP_PYTHON" -m carp.cli "$@"
