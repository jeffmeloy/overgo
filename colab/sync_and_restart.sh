#!/usr/bin/env bash
# sync_and_restart.sh: Pull latest book-studio commits on Colab, rebuild BookStudio
# in ~2 seconds, and restart the UI on :8090 without touching NVMe models or projects.
set -euo pipefail

WORKDIR="${OVERGO_WORKDIR:-/content/overgo-bookstudio}"
BRANCH="${OVERGO_BRANCH:-book-studio}"
export PATH="/usr/local/go/bin:$PATH"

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

pkill -f "bin/overgo-bookstudio " 2>/dev/null || true
sleep 0.5
nohup "$WORKDIR/bin/overgo-bookstudio" -listen 127.0.0.1:8090 -overgo http://127.0.0.1:8080 >/content/bookstudio.log 2>&1 &
sleep 1
curl -fsSL http://127.0.0.1:8090/api/health | head -c 260
echo ""
echo "BookStudio synced to $(git rev-parse --short HEAD) and running on :8090."
