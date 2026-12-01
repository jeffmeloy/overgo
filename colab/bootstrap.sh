#!/usr/bin/env bash
# bootstrap.sh: Set up and build Overgo on Google Colab (A100 / L4 / H100) or any Linux CUDA machine.
set -euo pipefail

REPO_URL="${OVERGO_REPO_URL:-https://github.com/jeffmeloy/overgo.git}"
REPO_BRANCH="${OVERGO_REPO_BRANCH:-linux-colab}"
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
    git clone --depth 1 --branch "$REPO_BRANCH" "$REPO_URL" "$WORKDIR"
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

cat > "$WORKDIR/local-models.json" << EOF
{
  "store": "${DATA_ROOT}/overgodb-store",
  "models": "${DATA_ROOT}/models",
  "datasets": "${DATA_ROOT}/datasets",
  "checkpoints": "${DATA_ROOT}/checkpoints"
}
EOF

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

echo "=== 5. Verifying CUDA driver & PTX kernel execution ==="
./bin/overgo-cuda-info
echo -n "cuda-smoke output: "
./bin/overgo-cuda-smoke

# Default unattended limits on Colab so a hung step, lane, or cycle phase stops
# before burning compute units. Override with OVERGO_COLAB_*_LIMIT if needed.
OVERGO_COLAB_STEP_LIMIT="${OVERGO_COLAB_STEP_LIMIT:-45m}"
OVERGO_COLAB_LANE_LIMIT="${OVERGO_COLAB_LANE_LIMIT:-90m}"
OVERGO_COLAB_PHASE_LIMIT="${OVERGO_COLAB_PHASE_LIMIT:-90m}"
export OVERGO_COLAB_STEP_LIMIT OVERGO_COLAB_LANE_LIMIT OVERGO_COLAB_PHASE_LIMIT

echo "=== Overgo Colab bootstrap complete! ==="
echo "Data root: $DATA_ROOT"
echo "Binaries:  $WORKDIR/bin/"
echo "Unattended loop: ./bin/overgo-loop -step-limit ${OVERGO_COLAB_STEP_LIMIT} -lane-limit ${OVERGO_COLAB_LANE_LIMIT} -phase-limit ${OVERGO_COLAB_PHASE_LIMIT}"
