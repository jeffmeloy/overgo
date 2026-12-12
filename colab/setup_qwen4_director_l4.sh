#!/usr/bin/env bash
# setup_qwen4_director_l4.sh: Provision live Qwen4-35B-A3B multimodal Director + VLM Reviewer
# via Overgo's native overgo-server + overgo-swap on Colab L4 (24 GB VRAM / 53 GB RAM).
set -euo pipefail

export PATH="/usr/local/go/bin:$PATH"
WORKDIR="${OVERGO_WORKDIR:-/content/overgo-bookstudio}"
DATA_ROOT="${OVERGO_DATA_ROOT:-/content/overgo_data}"
export OVERGO_DATA_ROOT="$DATA_ROOT"
MODEL_DIR="$DATA_ROOT/models/Qwen4-35B-A3B"
QUANT="${QWEN4_QUANT:-UD-IQ4_XS}" # 32.0 GB MoE (3B active) + 0.9 GB mmproj-BF16 -> fits 24 GB VRAM + 53 GB RAM!

mkdir -p "$MODEL_DIR/$QUANT" "$DATA_ROOT/overgodb-store" /content/bin

fetch() {
  local dst="$1" url="$2"
  if [ -s "$dst" ]; then
    echo "Cached: $(basename "$dst") ($(du -h "$dst" | cut -f1))"
  else
    echo "Downloading $(basename "$dst")..."
    aria2c -x 16 -s 16 -k 1M --file-allocation=none -d "$(dirname "$dst")" -o "$(basename "$dst").tmp" "$url" 2>/dev/null \
      || curl -fSL --retry 3 -o "${dst}.tmp" "$url"
    mv "${dst}.tmp" "$dst"
    echo "Ready: $(basename "$dst") ($(du -h "$dst" | cut -f1))"
  fi
}

command -v aria2c >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq install -y aria2)

echo "=== 1. Download Qwen4-35B-A3B ($QUANT split GGUF + mmproj-BF16.gguf) ==="
fetch "$MODEL_DIR/$QUANT/Qwen4-35B-A3B-${QUANT}-00001-of-00002.gguf" \
  "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/${QUANT}/Qwen4-35B-A3B-${QUANT}-00001-of-00002.gguf"
fetch "$MODEL_DIR/$QUANT/Qwen4-35B-A3B-${QUANT}-00002-of-00002.gguf" \
  "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/${QUANT}/Qwen4-35B-A3B-${QUANT}-00002-of-00002.gguf"
fetch "$MODEL_DIR/mmproj-BF16.gguf" \
  "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-BF16.gguf"

echo "=== 2. Build native Overgo CUDA server, swap supervisor, recipe tool, and BookStudio ==="
cd "$WORKDIR"
export CGO_ENABLED=1
go build -o /content/bin/overgo-server ./cmd/server
go build -o /content/bin/overgo-swap ./cmd/swap
go build -o /content/bin/overgo-recipe ./cmd/recipe
go build -o /content/bin/bookstudio ./cmd/bookstudio

echo "=== 3. Register Qwen4-35B-A3B + mmproj into OvergoDB store ==="
/content/bin/overgo-recipe register -path "$MODEL_DIR" || true

echo "=== 4. Launch overgo-swap (:8080, idle=20s auto-unload for seamless H3 VRAM handoff) ==="
pkill -f "/content/bin/overgo-swap" 2>/dev/null || true
pkill -f "/content/bin/overgo-server" 2>/dev/null || true
sleep 0.5
nohup /content/bin/overgo-swap \
  -listen 127.0.0.1:8080 \
  -server /content/bin/overgo-server \
  -idle 20s \
  -max-tokens 2048 \
  >/content/overgo_swap.log 2>&1 &

for i in $(seq 1 20); do
  if curl -fsS "http://127.0.0.1:8080/v1/models" >/dev/null 2>&1; then
    echo "Overgo Qwen4-35B-A3B swap proxy READY on http://127.0.0.1:8080:"
    curl -sS "http://127.0.0.1:8080/v1/models" | head -c 400
    echo ""
    exit 0
  fi
  sleep 1
done
echo "ERROR: overgo-swap did not start cleanly; tail /content/overgo_swap.log:" >&2
tail -n 30 /content/overgo_swap.log >&2
exit 1
