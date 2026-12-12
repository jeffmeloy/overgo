#!/usr/bin/env bash
# setup_h3_comfy_l4.sh: Provision ComfyUI + MiniMax H3 Ref2VA (Ada L4 FP8 scaled) +
# Pika H3 Flex 6-step LCM LoRA + ComfyUI-MiniMaxH3-LowVRAM on Colab L4 (24 GB VRAM / 53 GB RAM).
set -euo pipefail

COMFY_DIR="${COMFY_DIR:-/content/ComfyUI}"
MODELS_DIR="$COMFY_DIR/models"
PORT="${COMFY_PORT:-8188}"

echo "=== 1. Clone / update ComfyUI + LowVRAM H3 nodes ==="
if [ ! -d "$COMFY_DIR/.git" ]; then
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "$COMFY_DIR"
fi
mkdir -p "$COMFY_DIR/custom_nodes"
if [ ! -d "$COMFY_DIR/custom_nodes/ComfyUI-MiniMaxH3-LowVRAM/.git" ]; then
  git clone --depth 1 https://github.com/lericogit/ComfyUI-MiniMaxH3-LowVRAM.git "$COMFY_DIR/custom_nodes/ComfyUI-MiniMaxH3-LowVRAM"
fi

echo "=== 2. Install ComfyUI Python dependencies (using Colab CUDA 13 torch) ==="
pip install -q -r "$COMFY_DIR/requirements.txt"

echo "=== 3. Download MiniMax H3 Ref2VA (L4 FP8 Scaled) + Qwen3-VL H3-Encoder + VAEs + Pika H3 Flex LoRA ==="
mkdir -p "$MODELS_DIR/diffusion_models" "$MODELS_DIR/text_encoders" "$MODELS_DIR/vae" "$MODELS_DIR/loras"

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

# Install aria2 for 16-connection parallel HF downloads on Colab (~150-300 MB/s!)
command -v aria2c >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq install -y aria2)

# H3-Encoder (15.7 GB NVFP4 AWQ — fits L4 24GB + 53GB host RAM cleanly)
fetch "$MODELS_DIR/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"

# H3-VisualVAE (5.2 GB) + H3-AudioVAE (0.6 GB, 32kHz stereo joint AV lip-sync)
fetch "$MODELS_DIR/vae/minimax_h3_video_vae_fp16.safetensors" \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors"
fetch "$MODELS_DIR/vae/minimax_h3_audio_vae_fp32.safetensors" \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors"

# H3-Ref2VA Pruned FP8 Scaled (Ada sm_89 / L4 native FP8 Tensor Cores!)
fetch "$MODELS_DIR/diffusion_models/minimax_h3_ref2va_pruned_fp8_scaled.safetensors" \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_fp8_scaled.safetensors"

# Pika H3 Flex 6-step LCM speed LoRA for Ref2VA
fetch "$MODELS_DIR/loras/pika_h3_flex_ref2va_v1_bf16.safetensors" \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/pika_h3_flex_ref2va_v1_bf16.safetensors"

echo "=== 4. Launch ComfyUI H3 LowVRAM worker on 127.0.0.1:${PORT} ==="
pkill -f "ComfyUI/main.py" 2>/dev/null || true
sleep 0.5
nohup python3 "$COMFY_DIR/main.py" --listen 127.0.0.1 --port "$PORT" --lowvram --disable-auto-launch >/content/comfy_h3.log 2>&1 &

for i in $(seq 1 45); do
  if curl -fsS "http://127.0.0.1:${PORT}/system_stats" >/dev/null 2>&1; then
    echo "ComfyUI MiniMax H3 worker READY on http://127.0.0.1:${PORT}"
    curl -sS "http://127.0.0.1:${PORT}/object_info/MiniMaxH3ReferenceToVideo" | head -c 300
    echo ""
    exit 0
  fi
  sleep 2
done
echo "ERROR: ComfyUI did not become ready in time; tail /content/comfy_h3.log:" >&2
tail -n 40 /content/comfy_h3.log >&2
exit 1
