#!/usr/bin/env bash
# connect_local.sh: Register a remote Google Colab Overgo server as a native
# Overgo remote provider in your local OvergoDB store, retiring any stale
# Colab endpoint automatically.
#
# Usage:
#   ./colab/connect_local.sh --url https://xxxx.trycloudflare.com --key <api-key> [--model <model-id>] [--launch]
#   ./colab/connect_local.sh --retire [--name colab]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

PROVIDER_NAME="colab"
KEY_ENV="OVERGO_COLAB_API_KEY"
BASE_URL=""
API_KEY=""
MODEL_ID=""
CONTEXT_LEN=0
REPO_FLAG=""
RETIRE_ONLY=0
LAUNCH_GUI=0

while [ $# -gt 0 ]; do
  case "$1" in
    --url)      BASE_URL="$2"; shift 2 ;;
    --key)      API_KEY="$2"; shift 2 ;;
    --model)    MODEL_ID="$2"; shift 2 ;;
    --name)     PROVIDER_NAME="$2"; shift 2 ;;
    --key-env)  KEY_ENV="$2"; shift 2 ;;
    --context)  CONTEXT_LEN="$2"; shift 2 ;;
    --repo)     REPO_FLAG="$2"; shift 2 ;;
    --retire)   RETIRE_ONLY=1; shift ;;
    --launch)   LAUNCH_GUI=1; shift ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

RP_ARGS=()
if [ -n "$REPO_FLAG" ]; then
  RP_ARGS+=(-repo "$REPO_FLAG")
fi

# Retire any existing active declarations for this provider name so rotating a
# Colab tunnel URL never collides with the previous endpoint binding.
retire_existing() {
  local listed
  listed="$(go run ./cmd/remote-provider "${RP_ARGS[@]}" -list 2>/dev/null || true)"
  local prefix="remote://${PROVIDER_NAME}/"
  while IFS= read -r line; do
    local loc="${line%% *}"
    if [[ "$loc" == "${prefix}"* ]]; then
      echo "Retiring previous Colab declaration: $loc"
      go run ./cmd/remote-provider "${RP_ARGS[@]}" -retire "$loc" -reason "colab session rotated or disconnected"
    fi
  done <<< "$listed"
}

if [ "$RETIRE_ONLY" -eq 1 ]; then
  retire_existing
  echo "Done."
  exit 0
fi

if [ -z "$BASE_URL" ] || [ -z "$API_KEY" ]; then
  echo "ERROR: --url and --key are required (or pass --retire)." >&2
  exit 1
fi

# Normalize URL and ensure /v1 suffix for OpenAI-compatible chat/completions.
BASE_URL="${BASE_URL%/}"
if [[ "$BASE_URL" != */v1 ]]; then
  ENDPOINT="${BASE_URL}/v1"
else
  ENDPOINT="$BASE_URL"
fi

echo "Checking Colab Overgo server at ${ENDPOINT}/models..."
MODELS_JSON="$(curl -fsSL -H "Authorization: Bearer ${API_KEY}" "${ENDPOINT}/models")"

if [ -z "$MODEL_ID" ]; then
  MODEL_ID="$(python3 -c 'import json,sys; d=json.load(sys.stdin); items=d.get("data",[]); print(items[0]["id"] if items else "")' <<< "$MODELS_JSON")"
  if [ -z "$MODEL_ID" ]; then
    echo "ERROR: Could not auto-detect model id from ${ENDPOINT}/models; pass --model <id>." >&2
    echo "Response was: $MODELS_JSON" >&2
    exit 1
  fi
  echo "Detected remote model: $MODEL_ID"
fi

retire_existing

TMP_DECL="$(mktemp --suffix=.json)"
trap 'rm -f "$TMP_DECL"' EXIT

python3 - "$TMP_DECL" "$PROVIDER_NAME" "$ENDPOINT" "$KEY_ENV" "$MODEL_ID" "$CONTEXT_LEN" << 'PY'
import json, sys
out, name, endpoint, key_env, model, ctx_len = sys.argv[1:]
doc = {
    "name": name,
    "endpoint": endpoint,
    "key_environment": key_env,
    "models": [model],
}
if int(ctx_len) > 0:
    doc["context_length"] = int(ctx_len)
with open(out, "w") as f:
    json.dump(doc, f, indent=2)
PY

export "${KEY_ENV}=${API_KEY}"
go run ./cmd/remote-provider "${RP_ARGS[@]}" -declare "$TMP_DECL"

echo ""
echo "=== Colab GPU connected! ==="
echo "Remote location: remote://${PROVIDER_NAME}/${MODEL_ID}"
echo "Endpoint:        ${ENDPOINT}"
echo ""
echo "Export the session key in your shell before launching Overgo:"
echo "  export ${KEY_ENV}='${API_KEY}'"
echo "  ./overgo_gui.sh \"remote://${PROVIDER_NAME}/${MODEL_ID}\""

if [ "$LAUNCH_GUI" -eq 1 ]; then
  exec ./overgo_gui.sh "remote://${PROVIDER_NAME}/${MODEL_ID}"
fi
