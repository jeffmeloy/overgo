#!/usr/bin/env bash
# Fast (<2s) local verification loop for BookStudio development.
set -euo pipefail

cd "$(dirname "$0")/.."
go vet ./internal/bookstudio/... ./cmd/bookstudio/...
go test -race -count=1 ./internal/bookstudio/... ./cmd/bookstudio/...
go build -o bin/overgo-bookstudio ./cmd/bookstudio
echo "bookstudio_check: PASS"
