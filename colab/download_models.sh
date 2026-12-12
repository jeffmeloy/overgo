#!/usr/bin/env bash
# download_models.sh: Fetch curated BookStudio LoRAs into persistent Drive cache (if mounted)
# and link them into NVMe OVERGO_DATA_ROOT for fast Colab L4 sessions.
set -euo pipefail

PROFILE="${1:-h3-loras}"
DATA_ROOT="${OVERGO_DATA_ROOT:-/content/overgo_data}"
DRIVE_CACHE="${BOOKSTUDIO_DRIVE_CACHE:-/content/drive/MyDrive/overgo_bookstudio_cache}"

TARGET_LORAS="$DATA_ROOT/loras"
if [ -d "$DRIVE_CACHE" ]; then
  TARGET_LORAS="$DRIVE_CACHE/loras"
fi
mkdir -p "$TARGET_LORAS" "$DATA_ROOT/loras"

fetch_verified() {
  local name="$1" url="$2" expected_sha="$3"
  local dst="$TARGET_LORAS/$name"
  if [ -f "$dst" ]; then
    echo "Cached: $name"
  else
    echo "Downloading $name..."
    curl -fsSL -o "${dst}.tmp" "$url"
    if [ -n "$expected_sha" ]; then
      local got
      got="$(sha256sum "${dst}.tmp" | awk '{print $1}')"
      if [ "$got" != "$expected_sha" ]; then
        rm -f "${dst}.tmp"
        echo "ERROR: SHA-256 mismatch for $name (got $got, want $expected_sha)" >&2
        exit 1
      fi
    fi
    mv "${dst}.tmp" "$dst"
  fi
  if [ "$TARGET_LORAS" != "$DATA_ROOT/loras" ]; then
    ln -sfn "$dst" "$DATA_ROOT/loras/$name"
  fi
}

case "$PROFILE" in
  h3-loras)
    fetch_verified "natural_face_speech_h3_lora_v2_500.safetensors" \
      "https://huggingface.co/vpakarinen/natural-face-speech-h3-lora/resolve/main/natural_face_speech_h3_lora_v2_500.safetensors" \
      "40b1af6134ddf8597e6b9bfed1b97fc782bac6917e498f954effd34681ab881b"
    fetch_verified "camera_motion_h3_lora_v1_3000_pruned.safetensors" \
      "https://huggingface.co/Jojocodex/minimax-h3-Camera-Motion-lora/resolve/main/camera_motion_h3_lora_v1_3000_pruned.safetensors" \
      "9d7d98d7377f56efed3aa7d507f767936112d208906f49908ec9a8ae912be88b"
    echo "Verified H3 LoRAs ready in $DATA_ROOT/loras"
    ;;
  *)
    echo "Usage: $0 [h3-loras]" >&2
    exit 1
    ;;
esac
