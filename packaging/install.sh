#!/usr/bin/env sh
# Taut SHA-256 verified installer for macOS & Linux.
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/taut-lang/taut/main/packaging/install.sh | sh
# Optional env vars:
#   TAUT_VERSION=v0.1.0-alpha.1   (defaults to latest release / pre-release)
#   TAUT_REPO=taut-lang/taut      (override to install from a fork)
#   TAUT_INSTALL_DIR=$HOME/.taut
set -eu

REPO="${TAUT_REPO:-taut-lang/taut}"
INSTALL_DIR="${TAUT_INSTALL_DIR:-$HOME/.taut}"
VERSION="${TAUT_VERSION:-}"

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
  arm64|aarch64)       ARCH_PART="aarch64" ;;
  x86_64|amd64)        ARCH_PART="x86_64" ;;
  i386|i686|x86)       ARCH_PART="i686" ;;
  armv7l|armv7|armhf)  ARCH_PART="armv7" ;;
  *)
    echo "error: unsupported architecture '$ARCH'" >&2
    exit 1
    ;;
esac

if [ "$OS_PART" = "unknown-linux-gnu" ] && [ "$ARCH_PART" = "armv7" ]; then
  TARGET="armv7-unknown-linux-gnueabihf"
elif [ "$OS_PART" = "apple-darwin" ] && [ "$ARCH_PART" != "aarch64" ] && [ "$ARCH_PART" != "x86_64" ]; then
  echo "error: unsupported macOS architecture '$ARCH'" >&2
  exit 1
else
  TARGET="${ARCH_PART}-${OS_PART}"
fi

if [ -z "$VERSION" ]; then
  echo "Resolving latest Taut release from ${REPO}..."
  # Query releases list (includes pre-releases if no stable release exists yet)
  API_URL="https://api.github.com/repos/${REPO}/releases?per_page=1"
  VERSION="$(curl -fsSL "$API_URL" | sed -n 's/.*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  if [ -z "$VERSION" ]; then
    echo "error: could not resolve release tag from ${API_URL}; pass TAUT_VERSION=v..." >&2
    exit 1
  fi
fi

ARCHIVE="taut-${VERSION}-${TARGET}.tar.gz"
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
UNPACKED="${TMP_DIR}/taut-${VERSION}-${TARGET}"

mkdir -p "${INSTALL_DIR}/bin" "${INSTALL_DIR}/share/taut"
cp "${UNPACKED}/bin/taut" "${UNPACKED}/bin/taut-llm" "${UNPACKED}/bin/taut-dist" "${INSTALL_DIR}/bin/"
chmod +x "${INSTALL_DIR}/bin/taut" "${INSTALL_DIR}/bin/taut-llm" "${INSTALL_DIR}/bin/taut-dist"
rm -rf "${INSTALL_DIR}/share/taut/std"
cp -R "${UNPACKED}/share/taut/std" "${INSTALL_DIR}/share/taut/std"

echo ""
echo "Installed Taut to ${INSTALL_DIR}:"
"${INSTALL_DIR}/bin/taut" --version
echo ""
case ":${PATH}:" in
  *":${INSTALL_DIR}/bin:"*)
    echo "taut is already on your PATH."
    ;;
  *)
    echo "Add Taut to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}/bin:\$PATH\""
    ;;
esac
