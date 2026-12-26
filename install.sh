#!/usr/bin/env bash
set -euo pipefail

BIN_NAME="clipper-worker"
DOWNLOAD_URL="https://github.com/josemaniveldios/Clipper-Pro-Worker/releases/latest/download/clipper-worker-linux-amd64"

echo "Downloading Clipper Pro Worker..."
curl -fL "$DOWNLOAD_URL" -o "$BIN_NAME"
chmod +x "$BIN_NAME"

if [[ -n "${1:-}" ]]; then
  echo "Pairing worker with Clipper Pro Studio..."
  ./"$BIN_NAME" pair --token "$1" --api "${2:-https://clipper-pro-studio.vercel.app}"
fi

echo "Starting Clipper Pro Worker..."
exec ./"$BIN_NAME" worker
