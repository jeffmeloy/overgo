#!/usr/bin/env bash
# sync_and_restart.sh: Pull latest book-studio commits on Colab, rebuild BookStudio
# in ~2 seconds, and restart the UI on :8090 without touching NVMe models or projects.
set -euo pipefail

WORKDIR="${OVERGO_WORKDIR:-/content/overgo-bookstudio}"
DATA_ROOT="${OVERGO_DATA_ROOT:-/content/overgo_data}"
BRANCH="${OVERGO_BRANCH:-book-studio}"
export PATH="/usr/local/go/bin:$PATH"
export OVERGO_DATA_ROOT="$DATA_ROOT"
export BOOKSTUDIO_DATA_DIR="${BOOKSTUDIO_DATA_DIR:-$DATA_ROOT/bookstudio}"
mkdir -p "$DATA_ROOT/overgodb-store" "$DATA_ROOT/models" "$DATA_ROOT/loras" "$DATA_ROOT/datasets" "$BOOKSTUDIO_DATA_DIR"

cd "$WORKDIR"
git fetch origin "$BRANCH"
git reset --hard "origin/$BRANCH"
if [ -f /content/.colab_ptx_overlay.tar ]; then
  tar -xf /content/.colab_ptx_overlay.tar -C "$WORKDIR"
fi

echo "Rebuilding overgo-bookstudio & overgo-bookstudio-bench..."
export CGO_ENABLED=1
go build -o bin/overgo-bookstudio ./cmd/bookstudio
go build -o bin/overgo-bookstudio-bench ./cmd/bookstudio-bench

# Ensure overgo-swap (:8080) is running with OVERGO_DATA_ROOT
if ! curl -fsS http://127.0.0.1:8080/health >/dev/null 2>&1; then
  pkill -f "bin/overgo-swap " 2>/dev/null || true
  sleep 0.3
  nohup "$WORKDIR/bin/overgo-swap" -listen 127.0.0.1:8080 >/content/overgo_swap.log 2>&1 &
  sleep 1
fi

pkill -f "bin/overgo-bookstudio " 2>/dev/null || true
sleep 0.5
nohup "$WORKDIR/bin/overgo-bookstudio" -listen 127.0.0.1:8090 -overgo http://127.0.0.1:8080 >/content/bookstudio.log 2>&1 &
sleep 1
curl -fsSL http://127.0.0.1:8090/api/health | head -c 260
echo ""
echo -n "Overgo swap probe: "
curl -fsSL http://127.0.0.1:8090/api/overgo/probe | head -c 260
echo ""
echo "BookStudio synced to $(git rev-parse --short HEAD) and running on :8090."
