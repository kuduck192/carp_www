#!/usr/bin/env bash
# One planning baseline (procot | enpl | scope | dpdp) on a test-200 set, under the protocol of paper Table 1: every role on
# the batch-invariant Qwen3.5-9B server (CARP_BIC_URL, default :8002), greedy, thinking off, 3072 output tokens.
#   bash scripts/h100/run_baseline.sh <procot|enpl|scope|dpdp> <topdial|durecdial> [extra eval flags]
# Results: artifacts/runs/bic/table1/<dataset>/<method>. Asset paths come from env.sh (CARP_ENPL_BANK_DIR,
# CARP_SCOPE_LLAMA_GUARD, CARP_SCOPE_TRANSITIONS, CARP_SCOPE_REWARD_DIR, CARP_DPDP_CHECKPOINT_DIR, CARP_DPDP_ENCODER).
# SCOPE (about 23 GB) and DPDP (about 2 GB) load their models on CARP_TORCH_GPU (run.sh). Later flags override
# earlier ones (e.g. --output-dir, --sample-size).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/h100/env.sh"
METHOD="$1"
DATASET="$2"
shift 2
case "$DATASET" in
  topdial) KIND=auto; TDRL_DATASET=TopDial ;;
  durecdial) KIND=durecdial; TDRL_DATASET=DuRecDial2.0 ;;
  *) echo "unknown dataset: $DATASET" >&2; exit 2 ;;
esac
case "$METHOD" in
  procot) KWARGS=() ;;
  enpl)
    KWARGS=(--assistant-kwarg "enpl_bank_path=$CARP_ENPL_BANK_DIR/plan-bank.jsonl"
            --assistant-kwarg "enpl_bank_manifest_path=$CARP_ENPL_BANK_DIR/bank-manifest.json") ;;
  scope)
    KWARGS=(--assistant-kwarg "scope_llama_guard_path=$CARP_SCOPE_LLAMA_GUARD"
            --assistant-kwarg "scope_llama_guard_manifest_path=$CARP_SCOPE_LLAMA_GUARD/scope-asset-manifest.json"
            --assistant-kwarg "scope_transition_path=$CARP_SCOPE_TRANSITIONS"
            --assistant-kwarg "scope_reward_path=$CARP_SCOPE_REWARD_DIR/$TDRL_DATASET/checkpoint-best.pt") ;;
  dpdp)
    KWARGS=(--assistant-kwarg "dpdp_checkpoint_path=$CARP_DPDP_CHECKPOINT_DIR/$TDRL_DATASET/checkpoint-final.pt"
            --assistant-kwarg "dpdp_encoder_path=$CARP_DPDP_ENCODER") ;;
  *) echo "unknown baseline: $METHOD" >&2; exit 2 ;;
esac
exec bash "$ROOT/scripts/h100/run.sh" eval --assistant-adapter "$METHOD" \
  --dataset-path "$ROOT/data/eval/${DATASET}_test200_seed2911.jsonl" --dataset-kind "$KIND" \
  --output-dir "$ROOT/artifacts/runs/bic/table1/$DATASET/$METHOD" \
  --llm-base-url "${CARP_BIC_URL:-http://127.0.0.1:8002/v1}" --request-timeout-seconds 900 \
  --max-output-tokens 3072 --max-retries 40 --retry-backoff-seconds 10 --num-workers 24 --resume \
  "${KWARGS[@]}" "$@"
