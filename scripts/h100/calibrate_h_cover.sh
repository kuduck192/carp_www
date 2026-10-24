#!/usr/bin/env bash
# Development-set choice of H_cover: CARP-Full on TopDial dev-200 for each multiple of H_edge
# (runs in parallel), then freeze the best value to artifacts/frozen/topdial.json.
#   bash scripts/h100/calibrate_h_cover.sh <head.pt> <graphs_dir>
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HEAD="$1"
GRAPHS="$2"
source "$ROOT/scripts/h100/env.sh"
H_EDGE="$("$CARP_PYTHON" -c "import json, sys; print(json.load(open(sys.argv[1]))['h_edge'])" "$GRAPHS/thresholds.json")"
RUNS="$ROOT/artifacts/runs/dev200/topdial"
mkdir -p "$RUNS" "$ROOT/artifacts/logs" "$ROOT/artifacts/frozen"
for multiple in 0.5 0.75 1.0 1.5; do
  value="$("$CARP_PYTHON" -c "import sys; print(float(sys.argv[1]) * float(sys.argv[2]))" "$H_EDGE" "$multiple")"
  bash "$ROOT/scripts/h100/run.sh" eval --assistant-adapter carp_full \
    --dataset-path "$ROOT/data/eval/topdial_dev200_seed2911.jsonl" \
    --output-dir "$RUNS/carp_full_hc$multiple" \
    --carp-head-path "$HEAD" --carp-graph-path "$GRAPHS/carp_graph.pkl" \
    --carp-graph-samples-path "$GRAPHS/graph_samples.pkl" --carp-h-cover "$value" \
    --carp-ood-top-k 5 --carp-ood-num-candidates 3 --max-output-tokens 3072 \
    --max-retries 40 --retry-backoff-seconds 10 --num-workers 16 --resume \
    > "$ROOT/artifacts/logs/dev200-carp_full_hc$multiple.log" 2>&1 &
done
wait
bash "$ROOT/scripts/h100/run.sh" freeze-h-cover --runs "$RUNS"/carp_full_hc* \
  --thresholds "$GRAPHS/thresholds.json" --out "$ROOT/artifacts/frozen/topdial.json"
