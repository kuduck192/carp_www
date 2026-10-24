#!/usr/bin/env bash
# ORACLE / TEST-LEAKAGE EXPERIMENT. Builds a dataset's planning graphs from existing evaluation
# replays (which may include the test runs being evaluated), annotates them, and runs CARP-R and
# CARP-Full on that dataset's test-200. The numbers are an upper bound, not comparable to DiffTOD.
#   bash scripts/h100/replay_graph.sh <topdial|durecdial> <run_dir> [<run_dir> ...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATASET="$1"
shift
OUT="$ROOT/artifacts/replay/$DATASET"
HEAD="$ROOT/artifacts/heads/m2_l0.03/head.pt"
H_STEP=1.0587608814239502
H_COVER=1.0587608814239502
KIND=auto
[ "$DATASET" = durecdial ] && KIND=durecdial
mkdir -p "$OUT" "$ROOT/artifacts/logs"
run() { bash "$ROOT/scripts/h100/run.sh" "$@"; }

run replay-corpus --runs "$@" --out "$OUT/corpus/${DATASET}_replay.jsonl"
run embed-corpus --corpus "$OUT/corpus/${DATASET}_replay.jsonl" --out-dir "$OUT/embeddings"
run build-graph --head "$HEAD" --sim-corpus "$OUT/corpus/${DATASET}_replay.jsonl" \
  --embeddings-dir "$OUT/embeddings" --out-dir "$OUT/graphs" --h-step "$H_STEP"
run annotate --graph-dir "$OUT/graphs" --out-dir "$OUT/path_annotations/carp_graph" --workers 48
for method in carp_r carp_full; do
  run eval --assistant-adapter "$method" \
    --dataset-path "$ROOT/data/eval/${DATASET}_test200_seed2911.jsonl" --dataset-kind "$KIND" \
    --output-dir "$ROOT/artifacts/runs/test200_replay/$DATASET/$method" \
    --carp-head-path "$HEAD" --carp-graph-path "$OUT/graphs/carp_graph.pkl" \
    --carp-graph-samples-path "$OUT/graphs/graph_samples.pkl" --carp-h-cover "$H_COVER" \
    --carp-ood-top-k 5 --carp-ood-num-candidates 3 --max-output-tokens 3072 \
    --max-retries 40 --retry-backoff-seconds 10 --num-workers 16 --resume \
    > "$ROOT/artifacts/logs/test200_replay-$DATASET-$method.log" 2>&1 &
done
wait
