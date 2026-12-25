#!/usr/bin/env bash
# bootstrap.sh: Set up and build Overgo on Google Colab (A100 / L4 / H100) or any Linux CUDA machine.
set -euo pipefail

REPO_URL="${OVERGO_REPO_URL:-https://github.com/jeffmeloy/overgo.git}"
WORKDIR="${OVERGO_WORKDIR:-/content/overgo}"
DATA_ROOT="${OVERGO_DATA_ROOT:-/content/overgo_data}"

echo "=== 1. Checking NVIDIA GPU & CUDA libraries ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. In Colab, select Runtime -> Change runtime type -> GPU (A100, L4, or H100)." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader
COMPUTE_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '[:space:]')"
MAJOR="${COMPUTE_CAP%%.*}"
if [ -n "$MAJOR" ] && [ "$MAJOR" -lt 8 ]; then
  echo "WARNING: Detected compute capability $COMPUTE_CAP (< 8.0). Overgo requires Ampere (A100 sm_80), Ada (L4 sm_89), or Hopper (H100 sm_90)." >&2
fi

echo "=== 2. Preparing Overgo repository at $WORKDIR ==="
if [ ! -d "$WORKDIR/.git" ]; then
  if [ -d "$WORKDIR" ] && [ -f "$WORKDIR/go.mod" ]; then
    echo "Using existing Overgo source directory at $WORKDIR"
  else
    git clone --depth 1 "$REPO_URL" "$WORKDIR"
  fi
else
  echo "Repository already present at $WORKDIR"
fi

echo "=== 3. Ensuring Go toolchain declared by go.mod is installed ==="
GO_TOOLCHAIN="$(awk '$1 == "toolchain" { print $2; exit }' "$WORKDIR/go.mod")"
if [ -z "$GO_TOOLCHAIN" ]; then
  echo "ERROR: $WORKDIR/go.mod declares no toolchain directive." >&2
  exit 1
fi
GO_VERSION="${OVERGO_GO_VERSION:-${GO_TOOLCHAIN#go}}"
NEED_GO=1
if command -v go >/dev/null 2>&1; then
  CUR_GO="$(go version | awk '{print $3}')"
  if [ "$CUR_GO" = "$GO_TOOLCHAIN" ]; then
    echo "Using existing Go $CUR_GO ($(command -v go))"
    NEED_GO=0
  fi
fi
if [ "$NEED_GO" -eq 1 ]; then
  echo "Installing Go ${GO_VERSION} (${GO_TOOLCHAIN}) to /usr/local/go..."
  curl -fsSL "https://go.dev/dl/go${GO_VERSION}.linux-amd64.tar.gz" -o /tmp/go.tar.gz
  rm -rf /usr/local/go
  tar -C /usr/local -xzf /tmp/go.tar.gz
  rm -f /tmp/go.tar.gz
  export PATH="/usr/local/go/bin:$PATH"
  echo "Installed $(go version)"
fi
export GOTOOLCHAIN="$GO_TOOLCHAIN"

mkdir -p "$DATA_ROOT/overgodb-store" "$DATA_ROOT/models" "$DATA_ROOT/datasets" "$DATA_ROOT/checkpoints"
export OVERGO_DATA_ROOT="$DATA_ROOT"

echo "=== 4. Building Linux Overgo binaries ==="
cd "$WORKDIR"
mkdir -p bin
export CGO_ENABLED=1
go build -o bin/overgo-server ./cmd/server
go build -o bin/overgo-swap ./cmd/swap
go build -o bin/overgo-train ./cmd/train
go build -o bin/overgo-cuda-info ./cmd/cuda-info
go build -o bin/overgo-cuda-smoke ./cmd/cuda-smoke
go build -o bin/overgo-hf-hub ./cmd/hf-hub
go build -o bin/overgo-validate ./cmd/validate
go build -o bin/overgo-recipe ./cmd/recipe
go build -o bin/overgo-evaluate ./cmd/evaluate
go build -o bin/overgo-loop ./cmd/loop

echo "=== 5. Matching the CUDA driver library to Overgo's kernels ==="
# A driver older than the CUDA release that compiled the kernels refuses them (CUDA_ERROR_UNSUPPORTED_PTX_VERSION), as a
# 13.0 driver does kernels of 13.4. For the data-centre cards Colab has, NVIDIA's compatibility package brings that
# release's driver library, which works over the older driver.
KERNELS="$(sed -n 's|^// Cuda compilation tools, release \([0-9.]*\),.*|\1|p' internal/cuda/kernel/vector_add.ptx)"
DRIVER="$(./bin/overgo-cuda-info | sed -n 's|.*"driverVersion": "\([0-9.]*\)".*|\1|p')"
if [ "$(printf '%s\n' "$KERNELS" "$DRIVER" | sort -V | tail -n 1)" != "$DRIVER" ]; then
  echo "The driver takes kernels of CUDA $DRIVER, Overgo's are of $KERNELS: installing cuda-compat-${KERNELS/./-}"
  apt-get update -qq
  apt-get install -y -qq "cuda-compat-${KERNELS/./-}"
  export LD_LIBRARY_PATH="/usr/local/cuda-$KERNELS/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# The notebook's later cells start Overgo with it.
printf '%s' "${LD_LIBRARY_PATH:-}" > bin/library-path

echo "=== 6. Ensuring an FFmpeg that Overgo can use ==="
# Overgo tells the scale filter where a clip's colour samples sit (media.ResizeSiting). FFmpeg 4.4 does not know that
# option, so every frame that is read at another size than the clip's fails there.
if ! ffmpeg -hide_banner -h filter=scale 2>/dev/null | grep in_chroma_loc >/dev/null; then
  FFMPEG_RELEASE="${OVERGO_FFMPEG_RELEASE:-9.1}"
  echo "Installing FFmpeg $FFMPEG_RELEASE to /usr/local/bin..."
  curl -fsSL "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n${FFMPEG_RELEASE}-latest-linux64-gpl-${FFMPEG_RELEASE}.tar.xz" |
    tar -C /usr/local/bin -xJ --strip-components=2 --wildcards '*/bin/ffmpeg' '*/bin/ffprobe'
  hash -r
fi
ffmpeg -version | head -n 1

echo "=== 7. Verifying CUDA driver & PTX kernel execution ==="
./bin/overgo-cuda-info
echo -n "cuda-smoke output: "
./bin/overgo-cuda-smoke

echo "=== Overgo Colab bootstrap complete! ==="
echo "Data root: $DATA_ROOT"
echo "Binaries:  $WORKDIR/bin/"
