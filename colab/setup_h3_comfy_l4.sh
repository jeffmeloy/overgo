#!/usr/bin/env bash
# setup_h3_comfy_l4.sh: Provision ComfyUI + MiniMax H3 Cinema Quality Stack on Colab L4 (24 GB VRAM / 53 GB RAM / cu130):
#   - minimax_h3_ref2va_pruned_int8_convrot (Comfy-Org recommended cu130 precision quant!)
#   - minimax_h3_image_pruned_int8_convrot + minimax_h3_image_vae_fp16 (dedicated 1344x768 studio asset generator!)
#   - qwen3vl_32b_minimax_h3_nvfp4_awq (shared H3 multimodal encoder)
#   - minimax_h3_video_vae_fp16 + minimax_h3_audio_vae_fp32
#   - minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16 (er_sde + beta 8-step crisp turbo LoRA)
#   - minimax_h3_latent_upscaler_3d_conv_v1_fp16 (Stage-2 learned 3D-Conv latent upscaler!)
#   - ComfyUI-MiniMaxH3-LowVRAM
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
if [ ! -d "$COMFY_DIR/custom_nodes/ComfyUI-H3-Motion-Context/.git" ]; then
  git clone --depth 1 https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context.git "$COMFY_DIR/custom_nodes/ComfyUI-H3-Motion-Context"
fi

echo "=== 2. Install ComfyUI Python dependencies (using Colab CUDA 13 torch) ==="
pip install -q -r "$COMFY_DIR/requirements.txt"

echo "=== 3. Download MiniMax H3 INT8 ConvRot Cinema Stack + H3-Image + Turbo-8 v1.1 + 3D Latent Upscaler ==="
mkdir -p "$MODELS_DIR/diffusion_models" "$MODELS_DIR/text_encoders" "$MODELS_DIR/vae" "$MODELS_DIR/loras" "$MODELS_DIR/latent_upscale_models"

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

command -v aria2c >/dev/null 2>&1 && command -v ffmpeg >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq install -y aria2 ffmpeg)

# Remove older lower-precision fp8_scaled if present to save 21 GB NVMe
rm -f "$MODELS_DIR/diffusion_models/minimax_h3_ref2va_pruned_fp8_scaled.safetensors"

# Shared H3-Encoder (15.7 GB NVFP4 AWQ — shared by MiniMax-H3-Image and MiniMax-H3-Ref2VA)
fetch "$MODELS_DIR/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"

# H3-VisualVAE (5.2 GB) + H3-AudioVAE (0.6 GB, 32kHz stereo)
fetch "$MODELS_DIR/vae/minimax_h3_video_vae_fp16.safetensors" \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors"
fetch "$MODELS_DIR/vae/minimax_h3_audio_vae_fp32.safetensors" \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors"

# Stage-2 Learned 3D-Conv Latent Upscaler (691 MB — crisp 960x544 -> 1344x768 latent refinement)
fetch "$MODELS_DIR/latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors" \
  "https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"

STACK_MODE="${STACK_MODE:-v5-prism}"
if [ "$STACK_MODE" = "v5-prism" ] || [ "${DOWNLOAD_PRISM:-0}" = "1" ]; then
  # Recommended v5 CFG-distilled 8-step checkpoint (~18.9 GiB, BasicGuider + euler/beta + 12/3 shift)
  fetch "$MODELS_DIR/diffusion_models/PRISM_DMAD_PDMD_int8.safetensors" \
    "https://huggingface.co/OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM/resolve/main/PRISM_DMAD_PDMD_int8.safetensors"
fi

if [ "$STACK_MODE" != "v5-prism" ]; then
  fetch "$MODELS_DIR/vae/minimax_h3_image_vae_fp16.safetensors" \
    "https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/main/vae/minimax_h3_image_vae_fp16.safetensors"
  fetch "$MODELS_DIR/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors" \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
  fetch "$MODELS_DIR/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors" \
    "https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/main/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors"
  fetch "$MODELS_DIR/loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors" \
    "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors"
fi

echo "=== 4. Launch ComfyUI H3 LowVRAM worker on 127.0.0.1:${PORT} ==="
pkill -f "ComfyUI/main.py" 2>/dev/null || true
sleep 0.5
nohup python3 "$COMFY_DIR/main.py" --listen 127.0.0.1 --port "$PORT" --lowvram --cache-none --max-upload-size 512 --disable-auto-launch >/content/comfy_h3.log 2>&1 &

for i in $(seq 1 45); do
  if curl -fsS "http://127.0.0.1:${PORT}/system_stats" >/dev/null 2>&1; then
    echo "ComfyUI MiniMax H3 Cinema Stack READY on http://127.0.0.1:${PORT}"
    exit 0
  fi
  sleep 2
done
echo "ERROR: ComfyUI did not become ready in time; tail /content/comfy_h3.log:" >&2
tail -n 40 /content/comfy_h3.log >&2
exit 1
