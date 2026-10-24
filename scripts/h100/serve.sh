#!/usr/bin/env bash
# Start both vLLM servers inside one Slurm step that holds both GPUs:
#   GPU0: generation (assistant, user simulator, moderator, lookahead, annotator)
#   GPU1: embeddings, leaving memory for head training and graph building
# Launch from the login node:
#   nohup srun --jobid=$CARP_JOB_ID --overlap --ntasks=1 --cpus-per-task=16 \
#     --gres=gpu:nvidia_h100_80gb_hbm3:2 bash scripts/h100/serve.sh > serve.out 2>&1 &
# Deterministic generation with a larger batch: prefix CARP_BATCH_INVARIANT=1 CARP_MAX_NUM_SEQS=256
# CARP_MAX_BATCHED_TOKENS=32768 (the srun inherits them).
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
# CARP_BATCH_INVARIANT=1: batch-invariant kernels on the generation server, so greedy outputs do not depend on
# what else is batched. Qwen3.5 needs vLLM with upstream PR #60033 (CARP_VLLM_BIC_SITE, put first on PYTHONPATH).
# The embedding server stays stock, as when the graphs were embedded.
GEN_ENV=()
if [[ "${CARP_BATCH_INVARIANT:-0}" == "1" ]]; then
  GEN_ENV=(VLLM_BATCH_INVARIANT=1 PYTHONPATH="${CARP_VLLM_BIC_SITE:-$CARP_ARTIFACTS/vllm_bic/site}${PYTHONPATH:+:$PYTHONPATH}")
fi
# Scheduler limits of the generation server: concurrent sequences and tokens per step (vLLM default when unset).
GEN_BATCH=(--max-num-seqs "${CARP_MAX_NUM_SEQS:-64}")
if [[ -n "${CARP_MAX_BATCHED_TOKENS:-}" ]]; then
  GEN_BATCH+=(--max-num-batched-tokens "$CARP_MAX_BATCHED_TOKENS")
fi

env CUDA_VISIBLE_DEVICES=0 "${GEN_ENV[@]}" "$CARP_PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$CARP_GEN_MODEL_PATH" --served-model-name "$CARP_GENERATION_MODEL" \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --max-model-len 16384 "${GEN_BATCH[@]}" \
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
