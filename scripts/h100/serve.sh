#!/usr/bin/env bash
# Start both vLLM servers inside one Slurm step that holds both GPUs:
#   GPU0: generation (assistant, user simulator, moderator, lookahead, annotator)
#   GPU1: embeddings, leaving memory for head training and graph building
# Launch from the login node:
#   nohup srun --jobid=$CARP_JOB_ID --overlap --ntasks=1 --cpus-per-task=16 \
#     --gres=gpu:nvidia_h100_80gb_hbm3:2 bash scripts/h100/serve.sh > serve.out 2>&1 &
set -euo pipefail
source "$(dirname "$0")/env.sh"
LOG_DIR="$CARP_ARTIFACTS/logs"
mkdir -p "$LOG_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# Tools installed beside the interpreter (ninja for JIT kernels) without activating the venv.
export PATH="$(dirname "$CARP_PYTHON"):$PATH"
# FlashInfer JIT kernels need a CUDA >= 12.9 nvcc; the system toolkit is older.
if [[ -n "${CARP_CUDA_HOME:-}" ]]; then
  export CUDA_HOME="$CARP_CUDA_HOME" PATH="$CARP_CUDA_HOME/bin:$PATH"
fi
export FLASHINFER_WORKSPACE_BASE="$CARP_ARTIFACTS/kernel-cache"
# CARP_BATCH_INVARIANT=1: batch-invariant kernels, so greedy outputs do not depend on what else is batched.
if [[ "${CARP_BATCH_INVARIANT:-0}" == "1" ]]; then
  export VLLM_BATCH_INVARIANT=1
fi

CUDA_VISIBLE_DEVICES=0 "$CARP_PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$CARP_GEN_MODEL_PATH" --served-model-name "$CARP_GENERATION_MODEL" \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --max-model-len 16384 --max-num-seqs 64 \
  --no-enable-log-requests --no-enable-prefix-caching --language-model-only \
  > "$LOG_DIR/vllm-generation.log" 2>&1 &
GEN_PID=$!

CUDA_VISIBLE_DEVICES=1 "$CARP_PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$CARP_EMB_MODEL_PATH" --served-model-name "$CARP_EMBEDDING_MODEL" \
  --host 127.0.0.1 --port 8001 --dtype bfloat16 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.40 --max-model-len 8192 --max-num-seqs 64 \
  --no-enable-log-requests --no-enable-prefix-caching --runner pooling --convert embed \
  > "$LOG_DIR/vllm-embedding.log" 2>&1 &
EMB_PID=$!

trap 'kill $GEN_PID $EMB_PID 2>/dev/null || true' EXIT
echo "generation pid=$GEN_PID embedding pid=$EMB_PID; logs in $LOG_DIR"
# Stop both servers as soon as either one exits.
wait -n "$GEN_PID" "$EMB_PID"
