#!/usr/bin/env bash
# setup_qwen4_director_l4.sh: Provision live Swift-Qwen4-35B-A3B-LiberShift multimodal Director
# + VLM Reviewer 100% GPU-resident on Colab L4 (24 GB VRAM / 53 GB RAM) via llama.cpp with MTP drafting.
#
# Why Swift-Qwen4-35B-A3B-LiberShift MACaQ-R-Q3_K_M on 24 GB L4:
#   - 20.5B n-gram engram table stays mmap'd in host RAM (~11.5 GB), leaving GPU VRAM at ~19.5 GiB
#     for all 40 MoE layers + mmproj-F16 + MTP self-speculative draft head (--spec-type draft-mtp)!
#   - ~20-30x faster than CPU-offloaded MoE (~1000+ tok/s prompt eval, ~100 tok/s decode).
#   - Uses port :8081 (Colab proxy reserves :8080).
set -euo pipefail

DATA_ROOT="${OVERGO_DATA_ROOT:-/content/overgo_data}"
MODEL_DIR="$DATA_ROOT/models/Swift-Qwen4-35B-A3B-LiberShift"
QUANT="${SWIFT_QWEN4_QUANT:-MACaQ-R-Q3_K_M}" # 19.5 GiB VRAM on L4 (or MACaQ-R-Q4_K_S for 22.5 GiB @ 16K ctx)
GGUF_FILE="Swift-Qwen4-35B-A3B-LiberShift-${QUANT}.gguf"
MMPROJ_FILE="mmproj-Swift-Qwen4-35B-A3B-LiberShift-F16.gguf"
PORT="${QWEN4_PORT:-8081}"
CTX="${QWEN4_CTX:-24576}"

mkdir -p "$MODEL_DIR" /content/llama_cpp

fetch() {
  local dst="$1" url="$2"
  if [ -s "$dst" ]; then
    echo "Cached: $(basename "$dst") ($(du -h "$dst" | cut -f1))"
  else
    echo "Downloading $(basename "$dst")..."
    aria2c -x 16 -s 16 -k 1M --file-allocation=none -d "$(dirname "$dst")" -o "$(basename "$dst").tmp" "$url" 2>/dev/null \
      || curl -fSL --retry 3 -o "${dst}.tmp" "$url"
    mv "${dst}.tmp" "$dst"
    echo "Ready: $(basename "$dst") ($(du -h "$dst") | cut -f1)"
  fi
}

command -v aria2c >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq install -y aria2)

echo "=== 1. Download Swift-Qwen4-35B-A3B-LiberShift ($QUANT + F16 mmproj) ==="
HF_BASE="https://huggingface.co/akumaburn/Swift-Qwen4-35B-A3B-LiberShift-MACaQ-GGUF/resolve/main"
fetch "$MODEL_DIR/$GGUF_FILE" "$HF_BASE/$GGUF_FILE"
fetch "$MODEL_DIR/$MMPROJ_FILE" "$HF_BASE/$MMPROJ_FILE"

echo "=== 2. Launch llama-server (100% GPU on L4 + MTP drafting on :$PORT) ==="
pkill -f "llama-server" 2>/dev/null || true
sleep 1
export LD_LIBRARY_PATH="/content/llama_cpp:/content/llama_cpp/cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64:${LD_LIBRARY_PATH:-}"
nohup /content/llama_cpp/llama-server \
  -m "$MODEL_DIR/$GGUF_FILE" \
  --mmproj "$MODEL_DIR/$MMPROJ_FILE" \
  --alias "Qwen4-35B-A3B" \
  --host 127.0.0.1 \
  --port "$PORT" \
  -c "$CTX" \
  -ngl 99 \
  -fa on \
  --spec-type draft-mtp \
  --reasoning-budget 0 \
  --jinja \
  >/content/swift_qwen4_llama.log 2>&1 &

for i in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "Swift-Qwen4-35B-A3B-LiberShift ($QUANT, 100% GPU + MTP) READY on http://127.0.0.1:${PORT}"
    exit 0
  fi
  sleep 2
done
echo "ERROR: llama-server did not become ready; tail /content/swift_qwen4_llama.log:" >&2
tail -n 30 /content/swift_qwen4_llama.log >&2
exit 1
