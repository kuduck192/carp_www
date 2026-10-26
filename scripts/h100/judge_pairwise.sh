#!/usr/bin/env bash
# Blind pairwise LLM-judge study on TopDial test-200 (scripts/judge_pairwise.py): CARP vs. T-EPL and DiffTOD, judged by
# Qwen3.8-27B-FP8 as one offline vLLM batch on GPU1, beside the embedding server (about 45 GB at --gpu-util 0.55).
#   nohup bash scripts/h100/judge_pairwise.sh > judge_pairwise.out 2>&1 &
# Results: artifacts/judge_pairwise/topdial/{judgments.jsonl,summary.json}. Later flags override earlier ones.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/h100/env.sh"
source "$ROOT/scripts/h100/fp8_env.sh"
RUNS="$ROOT/artifacts/runs"
exec srun --jobid="$CARP_JOB_ID" --overlap --ntasks=1 --cpus-per-task=8 --gres=gpu:nvidia_h100_80gb_hbm3:2 \
  env PYTHONPATH="$ROOT/src" CUDA_VISIBLE_DEVICES=1 \
  "$CARP_PYTHON" "$ROOT/scripts/judge_pairwise.py" \
  --dataset-path "$ROOT/data/eval/topdial_test200_seed2911.jsonl" \
  --carp "$RUNS/bic/test200/topdial/carp_full_V1/results.jsonl" \
  --baseline "T-EPL=$RUNS/external/test200/topdial/tepl/results.jsonl" \
  --baseline "DiffTOD=$RUNS/bic/test200/topdial/difftod/results.jsonl" \
  --model "$CARP_ASSISTANT_MODEL_PATH" --model-name "$CARP_ASSISTANT_MODEL" \
  --out "$CARP_ARTIFACTS/judge_pairwise/topdial" "$@"
