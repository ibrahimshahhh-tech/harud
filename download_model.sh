#!/bin/sh
# Download and reassemble the Harud v12 GGUF model (1.95 GiB) from GitHub Releases.
set -e

REPO="ibrahimshahhh-tech/harud"
TAG="v12"
MODEL="kashmiri-svara-v12.Q4_K_M.gguf"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${ROOT}/models"
TMP_DIR="$(mktemp -d)"

trap 'rm -rf "$TMP_DIR"' EXIT
mkdir -p "$OUT_DIR"

echo "Downloading Harud v12 model parts from GitHub Releases..."
for part in aa ab ac; do
  echo "  -> ${MODEL}.part-${part}"
  curl -fL --progress-bar -o "${TMP_DIR}/${MODEL}.part-${part}" "${BASE_URL}/${MODEL}.part-${part}"
done
curl -fLsS -o "${TMP_DIR}/SHA256SUMS.txt" "${BASE_URL}/SHA256SUMS.txt"

echo "Reassembling ${OUT_DIR}/${MODEL}..."
cat "${TMP_DIR}/${MODEL}.part-aa" "${TMP_DIR}/${MODEL}.part-ab" "${TMP_DIR}/${MODEL}.part-ac" > "${OUT_DIR}/${MODEL}"

echo "Verifying SHA-256 checksum..."
if command -v shasum >/dev/null 2>&1; then
  (cd "$OUT_DIR" && shasum -a 256 -c "${TMP_DIR}/SHA256SUMS.txt")
elif command -v sha256sum >/dev/null 2>&1; then
  (cd "$OUT_DIR" && sha256sum -c "${TMP_DIR}/SHA256SUMS.txt")
fi

echo "Done! Model saved to: ${OUT_DIR}/${MODEL}"
