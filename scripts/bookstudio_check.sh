#!/usr/bin/env bash
# Fast (<2s) local verification loop for BookStudio development.
set -euo pipefail

cd "$(dirname "$0")/.."
go vet ./internal/bookstudio/... ./cmd/bookstudio/... ./cmd/bookstudio-bench/...
go test -race -count=1 ./internal/bookstudio/... ./cmd/bookstudio/... ./cmd/bookstudio-bench/...
go build -o bin/overgo-bookstudio ./cmd/bookstudio
go build -o bin/overgo-bookstudio-bench ./cmd/bookstudio-bench
echo "bookstudio_check: PASS"
