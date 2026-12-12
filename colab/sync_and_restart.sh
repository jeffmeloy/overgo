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

if [ "${SYNC_REEXEC:-0}" = "0" ]; then
  cd "$WORKDIR"
  git fetch origin "$BRANCH"
  git reset --hard "origin/$BRANCH"
  if [ -f /content/.colab_ptx_overlay.tar ]; then
    tar -xf /content/.colab_ptx_overlay.tar -C "$WORKDIR"
    git -c user.name="Colab" -c user.email="colab@local" add -A kernels/manifest.json internal/cuda/kernel/ internal/cuda/executor/ 2>/dev/null || true
    git -c user.name="Colab" -c user.email="colab@local" commit -m "colab: local CUDA 13.0 PTX overlay" 2>/dev/null || true
  fi
  export SYNC_REEXEC=1
  exec bash "$WORKDIR/colab/sync_and_restart.sh" "$@"
fi
cd "$WORKDIR"

echo "Rebuilding overgo-bookstudio & overgo-bookstudio-bench..."
export CGO_ENABLED=1
go build -o bin/overgo-bookstudio ./cmd/bookstudio
go build -o bin/overgo-bookstudio-bench ./cmd/bookstudio-bench
if [ "${REBUILD_OVERGO:-0}" = "1" ]; then
  echo "Rebuilding overgo-swap & overgo-server (with cached Colab PTX overlay)..."
  go build -o bin/overgo-swap ./cmd/swap
  go build -o bin/overgo-server ./cmd/server
  pkill -f "bin/overgo-swap " 2>/dev/null || true
  sleep 0.4
fi

# Seed OvergoDB architecture profile catalog on fresh Colab NVMe stores before overgo-swap opens it.
if ! curl -fsSI "http://${OVERGO_SWAP_ADDR:-127.0.0.1:8085}/health" 2>/dev/null | grep -qi "X-Overgo-Swap-Proxy"; then
  "$WORKDIR/bin/overgo-bookstudio-bench" -seed-overgodb
else
  # Refresh profiles by stopping idle swap briefly only if profiles aren't seeded yet
  if [ ! -f /content/.overgodb_profiles_seeded ]; then
    pkill -f "bin/overgo-swap " 2>/dev/null || true
    sleep 0.5
    "$WORKDIR/bin/overgo-bookstudio-bench" -seed-overgodb && touch /content/.overgodb_profiles_seeded
  fi
fi

# Ensure overgo-swap (:8085 — avoids Colab's built-in :8080 service) is running with OVERGO_DATA_ROOT
SWAP_ADDR="${OVERGO_SWAP_ADDR:-127.0.0.1:8085}"
if ! curl -fsSI "http://${SWAP_ADDR}/health" 2>/dev/null | grep -qi "X-Overgo-Swap-Proxy"; then
  pkill -f "bin/overgo-swap " 2>/dev/null || true
  sleep 0.3
  nohup "$WORKDIR/bin/overgo-swap" -listen "$SWAP_ADDR" >/content/overgo_swap.log 2>&1 &
  sleep 1.5
fi

pkill -f "bin/overgo-bookstudio " 2>/dev/null || true
sleep 0.5
nohup "$WORKDIR/bin/overgo-bookstudio" -listen 127.0.0.1:8090 -overgo "http://${SWAP_ADDR}" >/content/bookstudio.log 2>&1 &
sleep 1
curl -fsSL http://127.0.0.1:8090/api/health | head -c 260
echo ""
echo -n "Overgo swap probe: "
curl -fsSL http://127.0.0.1:8090/api/overgo/probe | head -c 300
echo ""
if ! curl -fsSL http://127.0.0.1:8090/api/overgo/probe | grep -q '"reachable":true'; then
  echo "--- /content/overgo_swap.log ---"
  tail -n 20 /content/overgo_swap.log 2>/dev/null || true
fi
echo "BookStudio synced to $(git rev-parse --short HEAD) and running on :8090 (swap: $SWAP_ADDR)."
