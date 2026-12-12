#!/usr/bin/env bash
# download_models.sh: Fetch curated BookStudio LoRAs and compact L4 Overgo models
# into persistent Drive cache (if mounted) and link them into NVMe OVERGO_DATA_ROOT.
set -euo pipefail

PROFILE="${1:-h3-loras}"
WORKDIR="${OVERGO_WORKDIR:-/content/overgo-bookstudio}"
DATA_ROOT="${OVERGO_DATA_ROOT:-/content/overgo_data}"
DRIVE_CACHE="${BOOKSTUDIO_DRIVE_CACHE:-/content/drive/MyDrive/overgo_bookstudio_cache}"
SWAP_URL="${OVERGO_SWAP_URL:-http://127.0.0.1:8085}"
export PATH="/usr/local/go/bin:$PATH"
export OVERGO_DATA_ROOT="$DATA_ROOT"

TARGET_LORAS="$DATA_ROOT/loras"
TARGET_MODELS="$DATA_ROOT/models"
if [ -d "$DRIVE_CACHE" ]; then
  TARGET_LORAS="$DRIVE_CACHE/loras"
  TARGET_MODELS="$DRIVE_CACHE/models"
fi
mkdir -p "$TARGET_LORAS" "$DATA_ROOT/loras" "$TARGET_MODELS" "$DATA_ROOT/models"

fetch_verified_file() {
  local dst="$1" url="$2" expected_sha="$3"
  mkdir -p "$(dirname "$dst")"
  if [ -f "$dst" ]; then
    echo "Cached: $(basename "$dst")"
  else
    echo "Downloading $(basename "$dst")..."
    curl -fsSL -o "${dst}.tmp" "$url"
    if [ -n "$expected_sha" ]; then
      local got
      got="$(sha256sum "${dst}.tmp" | awk '{print $1}')"
      if [ "$got" != "$expected_sha" ]; then
        rm -f "${dst}.tmp"
        echo "ERROR: SHA-256 mismatch for $(basename "$dst") (got $got, want $expected_sha)" >&2
        exit 1
      fi
    fi
    mv "${dst}.tmp" "$dst"
  fi
}

fetch_lora() {
  local name="$1" url="$2" expected_sha="$3"
  local dst="$TARGET_LORAS/$name"
  fetch_verified_file "$dst" "$url" "$expected_sha"
  if [ "$TARGET_LORAS" != "$DATA_ROOT/loras" ]; then
    ln -sfn "$dst" "$DATA_ROOT/loras/$name"
  fi
}

register_and_validate() {
  local model_dir="$1"
  echo "Registering $model_dir in overgo-swap ($SWAP_URL)..."
  curl -sS -w "\nHTTP %{http_code}\n" -X POST "$SWAP_URL/library/register" \
    -H "Content-Type: application/json" \
    -d "{\"kind\":\"model\",\"path\":\"$model_dir\"}"
  echo "Validating & activating $model_dir on L4 GPU..."
  curl -sS -w "\nHTTP %{http_code}\n" -X POST "$SWAP_URL/library/validate" \
    -H "Content-Type: application/json" \
    -d "{\"path\":\"$model_dir\"}"
}

download_h3_loras() {
  fetch_lora "natural_face_speech_h3_lora_v2_500.safetensors" \
    "https://huggingface.co/vpakarinen/natural-face-speech-h3-lora/resolve/main/natural_face_speech_h3_lora_v2_500.safetensors" \
    "40b1af6134ddf8597e6b9bfed1b97fc782bac6917e498f954effd34681ab881b"
  fetch_lora "camera_motion_h3_lora_v1_3000_pruned.safetensors" \
    "https://huggingface.co/Jojocodex/minimax-h3-Camera-Motion-lora/resolve/main/camera_motion_h3_lora_v1_3000_pruned.safetensors" \
    "9d7d98d7377f56efed3aa7d507f767936112d208906f49908ec9a8ae912be88b"
  echo "Verified H3 LoRAs ready in $DATA_ROOT/loras"
}

download_qwen_fast() {
  local name="Qwen2.5-1.5B-Instruct"
  local dst="$TARGET_MODELS/$name"
  if [ ! -f "$dst/config.json" ]; then
    echo "Downloading Qwen/Qwen2.5-1.5B-Instruct (~3.1 GB) via overgo-hf-hub..."
    "$WORKDIR/bin/overgo-hf-hub" download -dest "$dst" "Qwen/Qwen2.5-1.5B-Instruct"
  else
    echo "Cached: $name"
  fi
  if [ "$TARGET_MODELS" != "$DATA_ROOT/models" ]; then
    ln -sfn "$dst" "$DATA_ROOT/models/$name"
  fi
  register_and_validate "$DATA_ROOT/models/$name"
}

download_wan_official() {
  local name="Wan2.1-T2V-1.3B"
  local dst="$TARGET_MODELS/$name"
  fetch_verified_file "$dst/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors" \
    "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors" \
    "be531024cd9018cb5b48c40cfbb6a6191645b1c792eb8bf4f8c1c6e10f924dc5"
  fetch_verified_file "$dst/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" \
    "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" \
    "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68"
  fetch_verified_file "$dst/vae/wan_2.1_vae.safetensors" \
    "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors" \
    "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b"
  if [ "$TARGET_MODELS" != "$DATA_ROOT/models" ]; then
    ln -sfn "$dst" "$DATA_ROOT/models/$name"
  fi
  echo "Verified Wan2.1-T2V-1.3B official files ready in $DATA_ROOT/models/$name"
}

download_pocket_tts() {
  local name="pocket-tts"
  local dst="$TARGET_MODELS/$name"
  local base="https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/resolve/main"
  mkdir -p "$dst/embeddings_v3"
  fetch_verified_file "$dst/tts_b6369a24.safetensors" "$base/tts_b6369a24.safetensors" ""
  fetch_verified_file "$dst/tokenizer.model" "$base/tokenizer.model" ""
  for v in alba george marius javert jane charles; do
    fetch_verified_file "$dst/embeddings_v3/${v}.safetensors" "$base/embeddings_v3/${v}.safetensors" ""
  done
  cat > "$dst/pockettts_config.json" <<'JSON'
{
  "default_temperature": 0.7,
  "weights_path_without_voice_cloning": "hf://kyutai/pocket-tts-without-voice-cloning/tts_b6369a24.safetensors",
  "flow_lm": {
    "transformer": {
      "max_period": 10000,
      "num_heads": 16
    }
  },
  "mimi": {
    "frame_rate": 12.5,
    "sample_rate": 24000,
    "seanet": {
      "channels": 1,
      "compress": 2,
      "dimension": 512,
      "kernel_size": 7,
      "last_kernel_size": 3,
      "n_filters": 64,
      "ratios": [6, 5, 4],
      "residual_kernel_size": 3
    },
    "transformer": {
      "context": 250,
      "max_period": 10000,
      "num_heads": 8
    }
  }
}
JSON
  if [ "$TARGET_MODELS" != "$DATA_ROOT/models" ]; then
    ln -sfn "$dst" "$DATA_ROOT/models/$name"
  fi
  echo "Verified pocket-tts ready in $DATA_ROOT/models/$name"
}

download_drama3() {
  local tier="${1:-3bpw}"
  local dst="$TARGET_MODELS/Drama-3-GGUF"
  local back_file back_sha mm_file mm_sha
  case "$tier" in
    4bpw)
      back_file="drama3-4bpw-k256.gguf"
      back_sha="1b17612adea1d2b70e3608c4d3f6da5b51490703b28e5541d337432d8ac361f7"
      mm_file="mmproj-drama3-q8_0.gguf"
      mm_sha="db560d3c5ff124a19b188f8b4eea2775ef340f8322daa1247751cdb019bd54b5"
      ;;
    3bpw)
      back_file="drama3-3bpw-k192.gguf"
      back_sha="4ec0c4c7cb756d538d090b701ee7da14b97d0385bec73d04278f1aaad08f4b9d"
      mm_file="mmproj-drama3-q5_k.gguf"
      mm_sha="cd954c2e8c9e14460de1f6c504fb3b146f0955daebc3d796032dd7515a49b36d"
      ;;
    2bpw)
      back_file="drama3-2bpw-k192.gguf"
      back_sha="f3e3b8ae7773d93c5b7756c09fc79c9230755b70d9d3791710decd9da7e61acb"
      mm_file="mmproj-drama3-q4_k.gguf"
      mm_sha="3c4bc74e5ff080a210d13286ddd319aadb48eb37331baec5c9278c78b9230c5f"
      ;;
    *)
      echo "Unknown drama3 tier: $tier (use 2bpw, 3bpw, or 4bpw)" >&2
      exit 1
      ;;
  esac
  local base="https://huggingface.co/LattifAI/Drama-3-GGUF/resolve/main"
  fetch_verified_file "$dst/$back_file" "$base/$back_file" "$back_sha"
  fetch_verified_file "$dst/$mm_file" "$base/$mm_file" "$mm_sha"
  if [ "$TARGET_MODELS" != "$DATA_ROOT/models" ]; then
    ln -sfn "$dst" "$DATA_ROOT/models/Drama-3-GGUF"
  fi
  echo "Verified Drama 3 ($tier) ready in $DATA_ROOT/models/Drama-3-GGUF"
}

download_qwen4_q8() {
  local variant="${1:-unsloth}"
  local repo rev files name
  if [ "$variant" = "uncensored" ]; then
    name="Qwen4-35B-A3B-Uncensored-Q8_0"
    repo="AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
    rev="dbc6fe05b1d4f517c2a7f166f092b7ff91c844fd"
    files="Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf,Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf,mmproj-Qwen4-35B-A3B-BF16.gguf"
  else
    name="Qwen4-35B-A3B-Q8_0"
    repo="unsloth/Qwen4-35B-A3B-GGUF"
    rev="3260a77d6f04ad2a5b227b1915b6a1d148140fad"
    files="Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf,Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf,mmproj-BF16.gguf"
  fi
  local dst="$TARGET_MODELS/$name"
  echo "Downloading pinned $repo @ $rev (Q8_0 split shards + BF16 vision mmproj)..."
  "$WORKDIR/bin/overgo-hf-hub" download -revision "$rev" -files "$files" -dest "$dst" "$repo"
  if [ "$TARGET_MODELS" != "$DATA_ROOT/models" ]; then
    ln -sfn "$dst" "$DATA_ROOT/models/$name"
  fi
  echo "Verified $name ready in $DATA_ROOT/models/$name"
}

case "$PROFILE" in
  h3-loras)
    download_h3_loras
    ;;
  qwen-fast)
    download_qwen_fast
    ;;
  qwen4-q8)
    download_qwen4_q8 unsloth
    ;;
  qwen4-uncensored-q8)
    download_qwen4_q8 uncensored
    ;;
  wan-1.3b)
    download_wan_official
    ;;
  pocket-tts)
    download_pocket_tts
    ;;
  drama3-2bpw)
    download_drama3 2bpw
    ;;
  drama3-3bpw)
    download_drama3 3bpw
    ;;
  drama3-4bpw)
    download_drama3 4bpw
    ;;
  l4-starter)
    download_h3_loras
    download_qwen_fast
    download_wan_official
    ;;
  full-target)
    download_qwen4_q8 unsloth
    download_drama3 3bpw
    download_h3_loras
    ;;
  *)
    echo "Usage: $0 [h3-loras|qwen-fast|qwen4-q8|qwen4-uncensored-q8|wan-1.3b|drama3-2bpw|drama3-3bpw|drama3-4bpw|l4-starter|full-target]" >&2
    exit 1
    ;;
esac
