#!/usr/bin/env bash
# CARP-R and CARP-Full on the fixed test-200 sets (in parallel). DuRecDial reuses TopDial's head,
# per-domain graphs, annotations and frozen thresholds.
#   bash scripts/h100/run_test.sh <head.pt> <graphs_dir> <frozen_thresholds.json> [methods...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HEAD="$1"
GRAPHS="$2"
THRESHOLDS="$3"
shift 3
METHODS=("$@")
[ "${#METHODS[@]}" -eq 0 ] && METHODS=(carp_r carp_full)
mkdir -p "$ROOT/artifacts/logs"
for dataset in topdial durecdial; do
  kind=auto
  [ "$dataset" = durecdial ] && kind=durecdial
  for method in "${METHODS[@]}"; do
    bash "$ROOT/scripts/h100/run.sh" eval --assistant-adapter "$method" \
      --dataset-path "$ROOT/data/eval/${dataset}_test200_seed2911.jsonl" --dataset-kind "$kind" \
      --output-dir "$ROOT/artifacts/runs/test200/$dataset/$method" \
      --carp-head-path "$HEAD" --carp-graph-path "$GRAPHS/carp_graph.pkl" \
      --carp-graph-samples-path "$GRAPHS/graph_samples.pkl" --carp-thresholds-path "$THRESHOLDS" \
      --carp-ood-top-k 5 --carp-ood-num-candidates 3 --max-output-tokens 3072 \
      --max-retries 40 --retry-backoff-seconds 10 --num-workers 16 --resume \
      > "$ROOT/artifacts/logs/test200-$dataset-$method.log" 2>&1 &
  done
done
wait
