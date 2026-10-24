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
# FP8 block-scaled GEMM kernels are JIT-compiled against cuBLASLt and NVRTC, whose headers and libraries
# ship in the venv's nvidia-* wheels rather than in the slim CUDA toolkit; expose them (with unversioned
# library names for the linker) through a private directory.
NV="$("$CARP_PYTHON" -c "import nvidia; print(list(nvidia.__path__)[0])")"
EXTRA="$CARP_ARTIFACTS/cuda-extra"
mkdir -p "$EXTRA/lib"
for lib in "$NV"/cublas/lib/libcublas*.so.* "$NV"/cuda_nvrtc/lib/libnvrtc*.so.*; do
  [[ -e "$lib" ]] && ln -sfn "$lib" "$EXTRA/lib/$(basename "$lib" | sed -E 's/\.so\..*/.so/')"
done
export CPATH="$NV/cublas/include:$NV/cuda_nvrtc/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$EXTRA/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$EXTRA/lib:$NV/cublas/lib:$NV/cuda_nvrtc/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ "${CARP_BATCH_INVARIANT:-0}" == "1" ]]; then
  export VLLM_BATCH_INVARIANT=1
fi
exec env CUDA_VISIBLE_DEVICES=1 "$CARP_PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$CARP_ASSISTANT_MODEL_PATH" --served-model-name "$CARP_ASSISTANT_MODEL" \
  --host 127.0.0.1 --port 8002 --tensor-parallel-size 1 \
  --gpu-memory-utilization "${CARP_ASSISTANT_GPU_UTIL:-0.50}" --max-model-len 16384 --max-num-seqs 64 \
  --no-enable-log-requests --no-enable-prefix-caching --language-model-only \
  > "$LOG_DIR/vllm-assistant.log" 2>&1
