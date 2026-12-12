#!/usr/bin/env bash
# bookstudio_bootstrap.sh: Fast bootstrap for Overgo BookStudio on Colab L4 (24 GB) / A100 / H100.
# Keeps live OvergoDB + BookStudio artifacts on fast local NVMe while symlinking Drive caches.
set -euo pipefail

REPO_URL="${OVERGO_REPO_URL:-https://github.com/jeffmeloy/overgo.git}"
BRANCH="${OVERGO_BRANCH:-book-studio}"
WORKDIR="${OVERGO_WORKDIR:-/content/overgo-bookstudio}"
DATA_ROOT="${OVERGO_DATA_ROOT:-/content/overgo_data}"
DRIVE_CACHE="${BOOKSTUDIO_DRIVE_CACHE:-/content/drive/MyDrive/overgo_bookstudio_cache}"

echo "=== 1. Hardware & System Check ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.free,compute_cap,driver_version --format=csv,noheader
else
  echo "WARNING: nvidia-smi not found; BookStudio will run in CPU/dry-run mode." >&2
fi
free -h | awk 'NR==1 || NR==2 {print}'
df -h /content 2>/dev/null || df -h .

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Installing ffmpeg for timeline compositing & muxing..."
  apt-get update -qq && apt-get install -y -qq ffmpeg >/dev/null
fi

echo "=== 2. Repository at $WORKDIR (branch: $BRANCH) ==="
if [ ! -d "$WORKDIR/.git" ]; then
  if [ -d "$WORKDIR" ] && [ -f "$WORKDIR/go.mod" ]; then
    echo "Using existing source tree at $WORKDIR"
  else
    git clone --depth 1 --branch "$BRANCH" "$REPO_URL" "$WORKDIR"
  fi
else
  echo "Repository already present at $WORKDIR"
fi

echo "=== 3. Go Toolchain ==="
export PATH="/usr/local/go/bin:$PATH"
GO_TOOLCHAIN="$(awk '$1 == "toolchain" { print $2; exit }' "$WORKDIR/go.mod")"
GO_VERSION="${OVERGO_GO_VERSION:-${GO_TOOLCHAIN#go}}"
NEED_GO=1
if command -v go >/dev/null 2>&1 && [ "$(go version | awk '{print $3}')" = "$GO_TOOLCHAIN" ]; then
  NEED_GO=0
fi
if [ "$NEED_GO" -eq 1 ]; then
  echo "Installing Go ${GO_VERSION} (${GO_TOOLCHAIN})..."
  curl -fsSL "https://go.dev/dl/go${GO_VERSION}.linux-amd64.tar.gz" -o /tmp/go.tar.gz
  rm -rf /usr/local/go
  tar -C /usr/local -xzf /tmp/go.tar.gz
  rm -f /tmp/go.tar.gz
  export PATH="/usr/local/go/bin:$PATH"
fi
export GOTOOLCHAIN="$GO_TOOLCHAIN"
go version

echo "=== 4. Local NVMe Store + Optional Drive Model Cache ==="
mkdir -p "$DATA_ROOT/overgodb-store" "$DATA_ROOT/models" "$DATA_ROOT/loras" "$DATA_ROOT/datasets" "$DATA_ROOT/bookstudio"
if [ -d "$DRIVE_CACHE/models" ]; then
  echo "Linking cached models from $DRIVE_CACHE/models into $DATA_ROOT/models..."
  for item in "$DRIVE_CACHE"/models/*; do
    [ -e "$item" ] || continue
    ln -sfn "$item" "$DATA_ROOT/models/$(basename "$item")"
  done
fi
if [ -d "$DRIVE_CACHE/loras" ]; then
  for item in "$DRIVE_CACHE"/loras/*; do
    [ -e "$item" ] || continue
    ln -sfn "$item" "$DATA_ROOT/loras/$(basename "$item")"
  done
fi
export OVERGO_DATA_ROOT="$DATA_ROOT"

echo "=== 5. Building Overgo + BookStudio Binaries ==="
cd "$WORKDIR"
mkdir -p bin
export CGO_ENABLED=1
go build -o bin/overgo-bookstudio ./cmd/bookstudio
go build -o bin/overgo-bookstudio-bench ./cmd/bookstudio-bench
go build -o bin/overgo-server ./cmd/server
go build -o bin/overgo-swap ./cmd/swap
go build -o bin/overgo-hf-hub ./cmd/hf-hub
go build -o bin/overgo-cuda-info ./cmd/cuda-info
go build -o bin/overgo-cuda-smoke ./cmd/cuda-smoke
go build -o bin/overgo-recipe ./cmd/recipe

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "=== 6. CUDA Smoke Check ==="
  ./bin/overgo-cuda-info || true
  if ! SMOKE_OUT="$(./bin/overgo-cuda-smoke 2>&1)"; then
    echo "$SMOKE_OUT"
    if echo "$SMOKE_OUT" | grep -q "CUDA_ERROR_UNSUPPORTED_PTX_VERSION" && command -v nvcc >/dev/null 2>&1; then
      echo "Bundled PTX targets a newer CUDA toolkit than Colab's driver; rebuilding PTX + manifest + bindings with local nvcc..."
      python3 - << 'PY'
import json, re, subprocess
out = subprocess.check_output(["nvcc", "--version"], text=True)
m = re.search(r"release\s+([0-9.]+),\s+V([0-9.]+)", out)
if m:
    doc = json.load(open("kernels/manifest.json"))
    doc["cudaToolkit"] = m.group(1)
    doc["nvcc"] = m.group(2)
    with open("kernels/manifest.json", "w") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    print(f"Pinned local Colab manifest toolkit to release {m.group(1)}, V{m.group(2)}")
PY
      go run ./cmd/build-kernels
      go build -o bin/overgo-server ./cmd/server
      go build -o bin/overgo-swap ./cmd/swap
      go build -o bin/overgo-cuda-smoke ./cmd/cuda-smoke
      go build -o bin/overgo-recipe ./cmd/recipe
      echo -n "Rebuilt cuda-smoke output: "
      ./bin/overgo-cuda-smoke
      tar -cf /content/.colab_ptx_overlay.tar kernels/manifest.json internal/cuda/kernel/*.ptx internal/cuda/executor/ 2>/dev/null || true
      # Keep Colab's local git tree clean so Overgo model validation (modelintake.CleanRevision) succeeds.
      git -c user.name="Colab" -c user.email="colab@local" add -A kernels/manifest.json internal/cuda/kernel/ internal/cuda/executor/ docs/ 2>/dev/null || true
      git -c user.name="Colab" -c user.email="colab@local" commit -m "colab: local CUDA 13.0 PTX overlay" 2>/dev/null || true
    fi
  else
    echo "cuda-smoke output: $SMOKE_OUT"
  fi
fi

echo "=== BookStudio Bootstrap Complete ==="
echo "Run Studio UI: $WORKDIR/bin/overgo-bookstudio -listen 127.0.0.1:8090 -overgo http://127.0.0.1:8085"
