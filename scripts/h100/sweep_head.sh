#!/usr/bin/env bash
# Head sweep over margin M x hinge weight lambda. One lane per margin runs in parallel on the
# torch GPU; each lane trains its hinge weights in sequence. Outputs go to artifacts/heads/m<M>_l<lambda>/.
#   bash scripts/h100/sweep_head.sh [extra train-head args]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/artifacts/heads"
LOGS="$ROOT/artifacts/logs"
mkdir -p "$OUT" "$LOGS"
export OMP_NUM_THREADS=4 CARP_CPUS=4
for margin in 2 3 5; do
  (
    for weight in 0.03 0.1 0.3; do
      name="m${margin}_l${weight}"
      bash "$ROOT/scripts/h100/run.sh" train-head --out-dir "$OUT/$name" --margin "$margin" \
        --hinge-weight "$weight" "$@" > "$LOGS/train-head-$name.log" 2>&1 || echo "failed: $name" >&2
    done
  ) &
done
wait
