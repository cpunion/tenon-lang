#!/usr/bin/env sh
# Tenon SHA-256 verified installer for macOS & Linux.
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/cpunion/tenon-lang/main/packaging/install.sh | sh
# Optional env vars:
#   TENON_VERSION=v0.1.0-alpha.1   (defaults to latest release / pre-release)
#   TENON_REPO=cpunion/tenon-lang  (set to tenon-lang/tenon after org migration)
#   TENON_INSTALL_DIR=$HOME/.tenon
set -eu

REPO="${TENON_REPO:-cpunion/tenon-lang}"
INSTALL_DIR="${TENON_INSTALL_DIR:-$HOME/.tenon}"
VERSION="${TENON_VERSION:-}"

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "error: required command '$1' not found" >&2
    exit 1
  fi
}

need_cmd curl
need_cmd tar

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS" in
  Darwin) OS_PART="apple-darwin" ;;
  Linux)  OS_PART="unknown-linux-gnu" ;;
  *)
    echo "error: unsupported OS '$OS' (use install.ps1 on Windows)" >&2
    exit 1
    ;;
esac

case "$ARCH" in
  arm64|aarch64) ARCH_PART="aarch64" ;;
  x86_64|amd64)  ARCH_PART="x86_64" ;;
  *)
    echo "error: unsupported architecture '$ARCH'" >&2
    exit 1
    ;;
esac

TARGET="${ARCH_PART}-${OS_PART}"

if [ -z "$VERSION" ]; then
  echo "Resolving latest Tenon release from ${REPO}..."
  # Query releases list (includes pre-releases if no stable release exists yet)
  API_URL="https://api.github.com/repos/${REPO}/releases?per_page=1"
  VERSION="$(curl -fsSL "$API_URL" | sed -n 's/.*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  if [ -z "$VERSION" ]; then
    echo "error: could not resolve release tag from ${API_URL}; pass TENON_VERSION=v..." >&2
    exit 1
  fi
fi

ARCHIVE="tenon-${VERSION}-${TARGET}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading ${ARCHIVE} (${REPO} ${VERSION})..."
curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMP_DIR}/${ARCHIVE}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"

EXPECTED_SHA="$(awk -v f="$ARCHIVE" '$2 == f || $2 == ("*" f) { print $1; exit }' "${TMP_DIR}/SHA256SUMS.txt")"
if [ -z "$EXPECTED_SHA" ]; then
  echo "error: ${ARCHIVE} not found in SHA256SUMS.txt" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_SHA="$(sha256sum "${TMP_DIR}/${ARCHIVE}" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL_SHA="$(shasum -a 256 "${TMP_DIR}/${ARCHIVE}" | awk '{print $1}')"
else
  echo "error: neither sha256sum nor shasum found" >&2
  exit 1
fi

if [ "$EXPECTED_SHA" != "$ACTUAL_SHA" ]; then
  echo "error: SHA-256 checksum mismatch for ${ARCHIVE}" >&2
  echo "  expected: ${EXPECTED_SHA}" >&2
  echo "  actual:   ${ACTUAL_SHA}" >&2
  exit 1
fi
echo "SHA-256 verified: ${ACTUAL_SHA}"

tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "${TMP_DIR}"
UNPACKED="${TMP_DIR}/tenon-${VERSION}-${TARGET}"

mkdir -p "${INSTALL_DIR}/bin" "${INSTALL_DIR}/share/tenon"
cp "${UNPACKED}/bin/tenon" "${UNPACKED}/bin/tenon-llm" "${UNPACKED}/bin/tenon-dist" "${INSTALL_DIR}/bin/"
chmod +x "${INSTALL_DIR}/bin/tenon" "${INSTALL_DIR}/bin/tenon-llm" "${INSTALL_DIR}/bin/tenon-dist"
rm -rf "${INSTALL_DIR}/share/tenon/std"
cp -R "${UNPACKED}/share/tenon/std" "${INSTALL_DIR}/share/tenon/std"

echo ""
echo "Installed Tenon to ${INSTALL_DIR}:"
"${INSTALL_DIR}/bin/tenon" --version
echo ""
case ":${PATH}:" in
  *":${INSTALL_DIR}/bin:"*)
    echo "tenon is already on your PATH."
    ;;
  *)
    echo "Add Tenon to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}/bin:\$PATH\""
    ;;
esac
