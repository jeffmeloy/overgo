#!/usr/bin/env bash
# Pack the book-studio branch into a clean tarball for zero-push Google Colab upload.
set -euo pipefail

cd "$(dirname "$0")/.."
OUT="${1:-/tmp/overgo-bookstudio.tar.gz}"
git archive --format=tar.gz -o "$OUT" HEAD
ls -lh "$OUT"
echo "Upload $OUT to Colab (/content/overgo-bookstudio.tar.gz) and set SOURCE_MODE = 'tarball' in colab/bookstudio_l4.ipynb."
