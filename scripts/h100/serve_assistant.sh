#!/usr/bin/env bash
# Optional second generation server for the assistant only (e.g. a larger backbone), on GPU1 beside
# the embedding server. User simulator and moderator stay on the GPU0 server.
#   nohup srun --jobid=$CARP_JOB_ID --overlap --ntasks=1 --cpus-per-task=8 \
#     --gres=gpu:nvidia_h100_80gb_hbm3:2 bash scripts/h100/serve_assistant.sh > serve_assistant.out 2>&1 &
# Then pass: --assistant-llm-base-url http://127.0.0.1:8002/v1 --assistant-model "$CARP_ASSISTANT_MODEL"
set -euo pipefail
source "$(dirname "$0")/env.sh"
LOG_DIR="$CARP_ARTIFACTS/logs"
mkdir -p "$LOG_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PATH="$(dirname "$CARP_PYTHON"):$PATH"
if [[ -n "${CARP_CUDA_HOME:-}" ]]; then
  export CUDA_HOME="$CARP_CUDA_HOME" PATH="$CARP_CUDA_HOME/bin:$PATH"
fi
export FLASHINFER_WORKSPACE_BASE="$CARP_ARTIFACTS/kernel-cache"
if [[ "${CARP_BATCH_INVARIANT:-0}" == "1" ]]; then
  export VLLM_BATCH_INVARIANT=1
fi
exec env CUDA_VISIBLE_DEVICES=1 "$CARP_PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$CARP_ASSISTANT_MODEL_PATH" --served-model-name "$CARP_ASSISTANT_MODEL" \
  --host 127.0.0.1 --port 8002 --tensor-parallel-size 1 \
  --gpu-memory-utilization "${CARP_ASSISTANT_GPU_UTIL:-0.50}" --max-model-len 16384 --max-num-seqs 64 \
  --no-enable-log-requests --no-enable-prefix-caching --language-model-only \
  > "$LOG_DIR/vllm-assistant.log" 2>&1
