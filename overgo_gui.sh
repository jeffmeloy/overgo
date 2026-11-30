#!/usr/bin/env bash
# overgo_gui.sh: Linux/macOS launcher for Overgo's browser workbench and
# model-swap proxy (counterpart to overgo_gui.bat).
#
# Usage:
#   ./overgo_gui.sh                              # start with no default model
#   ./overgo_gui.sh /path/to/model.gguf          # start serving a GGUF/dir model
#   ./overgo_gui.sh "" -training -model-builder  # enable training & model builder
#
# Environment overrides:
#   OVERGO_LISTEN   proxy listen address (default 127.0.0.1:8080)
#   OVERGO_REPO     OvergoDB store path (default resolved from local-models.json / OVERGO_DATA_ROOT)
#   OVERGO_NO_OPEN  set to 1 to skip opening the browser (useful over SSH or Colab)
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL="${1:-}"
if [ $# -gt 0 ]; then
  shift
fi
EXTRA_FLAGS=("$@")

LISTEN="${OVERGO_LISTEN:-127.0.0.1:8080}"

GO_TOOLCHAIN="$(awk '$1 == "toolchain" { print $2; exit }' go.mod)"
if [ -n "$GO_TOOLCHAIN" ]; then
  export GOTOOLCHAIN="$GO_TOOLCHAIN"
fi

echo "Building overgo server, swap proxy, and trainer..."
mkdir -p bin
go build -o bin/overgo-server ./cmd/server
go build -o bin/overgo-swap ./cmd/swap
go build -o bin/overgo-train ./cmd/train

ARGS=(-listen "$LISTEN" -server bin/overgo-server)
if [ -n "${OVERGO_REPO:-}" ]; then
  ARGS+=(-repo "$OVERGO_REPO")
fi
if [ -n "$MODEL" ]; then
  echo "Starting on $MODEL -- switch models from the GUI's model pill."
  ARGS+=(-default "$MODEL")
else
  echo "Starting with no default model -- pick one from the GUI's model pill."
fi
if [ ${#EXTRA_FLAGS[@]} -gt 0 ]; then
  ARGS+=("${EXTRA_FLAGS[@]}")
fi

URL="http://${LISTEN}/"
if [ "${OVERGO_NO_OPEN:-0}" != "1" ] && { [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; }; then
  if command -v xdg-open >/dev/null 2>&1; then
    (sleep 1 && xdg-open "$URL" >/dev/null 2>&1) &
  fi
fi

echo "Workbench: $URL"
echo "Press Ctrl+C to stop the server."
exec ./bin/overgo-swap "${ARGS[@]}"
