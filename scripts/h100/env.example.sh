# Copy to scripts/h100/env.sh (gitignored) and fill in machine-specific paths.
export CARP_JOB_ID=61554
# Python with vLLM 0.30 + torch (cu129); carp runs from the same interpreter via PYTHONPATH.
export CARP_PYTHON=/path/to/runtime/.venv/bin/python
export CARP_GEN_MODEL_PATH=/path/to/models/Qwen3.5-9B/<revision>
export CARP_EMB_MODEL_PATH=/path/to/models/Qwen3-Embedding-8B/<revision>
# CUDA toolkit (>= 12.9) used by vLLM/FlashInfer JIT kernels.
export CARP_CUDA_HOME=/path/to/toolchains/cuda-12.9.1
export CARP_ARTIFACTS=/mnt/data/$USER/carp_www/artifacts

export CARP_GENERATION_MODEL=Qwen/Qwen3.5-9B
export CARP_EMBEDDING_MODEL=Qwen/Qwen3-Embedding-8B
export CARP_LLM_BASE_URL=http://127.0.0.1:8000/v1
export CARP_EMBEDDING_BASE_URL=http://127.0.0.1:8001/v1
# Optional assistant-only backbone (scripts/h100/serve_assistant.sh, port 8002).
export CARP_ASSISTANT_MODEL_PATH=/path/to/models/Qwen3.8-27B-FP8/<snapshot>
export CARP_ASSISTANT_MODEL=Qwen/Qwen3.8-27B-FP8
# Planning baselines of Table 1 (scripts/h100/run_baseline.sh): the colleague's pre-built assets.
export CARP_ENPL_BANK_DIR=/path/to/enpl/<run>/bank
export CARP_SCOPE_LLAMA_GUARD=/path/to/scope/assets/Meta-Llama-Guard-2-8B/7d257f3c1a0ec6ed99b2cb715027149dfb9784ef
export CARP_SCOPE_TRANSITIONS=/path/to/scope/assets/transition_models/deterministic
export CARP_SCOPE_REWARD_DIR=/path/to/scope/<run>/reward-training
export CARP_DPDP_CHECKPOINT_DIR=/path/to/dpdp/<run>/selfplay
export CARP_DPDP_ENCODER=/path/to/models/roberta-large/722cf37b1afa9454edce342e7895e588b6ff1d59
