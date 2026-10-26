# Environment for running the FP8 Qwen3.8-27B checkpoint with vLLM on the allocated node; sourced after env.sh by
# serve_assistant.sh and judge_pairwise.sh.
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
