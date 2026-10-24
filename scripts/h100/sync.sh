#!/usr/bin/env bash
# Mirror this repository (including .git) to the H100 host. GitHub SSH is blocked there,
# so code moves by rsync; artifacts and machine-specific env files stay on the remote side.
#   bash scripts/h100/sync.sh [remote_dir]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
REMOTE_HOST="${CARP_SSH_HOST:-H100}"
REMOTE_DIR="${1:-/mnt/data/duclm3/carp_www}"
rsync -az --delete \
  --exclude artifacts/ --exclude .venv/ --exclude __pycache__/ --exclude .pytest_cache/ \
  --exclude .ruff_cache/ --exclude scripts/h100/env.sh \
  "$ROOT/" "$REMOTE_HOST:$REMOTE_DIR/"
ssh "$REMOTE_HOST" "cd $REMOTE_DIR && git log --oneline -1 && git status --short | head -5"
