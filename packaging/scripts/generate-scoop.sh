#!/usr/bin/env bash
# Generates a release-ready Scoop manifest (taut.json) populated with exact SHA-256 sums.
# Usage:
#   generate-scoop.sh <tag> <sha256sums_file> <github_repo> <out_json>
set -euo pipefail

TAG="$1"
SUMS="$2"
REPO="$3"
OUT="$4"
VER="${TAG#v}"

sha_for() {
  awk -v f="$1" '$2 == f || $2 == ("*" f) { print $1; exit }' "${SUMS}"
}

SHA_X64="$(sha_for "taut-${TAG}-x86_64-pc-windows-msvc.zip")"
SHA_ARM64="$(sha_for "taut-${TAG}-aarch64-pc-windows-msvc.zip")"
SHA_X86="$(sha_for "taut-${TAG}-i686-pc-windows-msvc.zip")"

mkdir -p "$(dirname "${OUT}")"
cat > "${OUT}" <<EOF
{
  "version": "${VER}",
  "description": "Zero-GC systems, GPU, and AI programming language with progressive formal verification",
  "homepage": "https://taut-lang.github.io/",
  "license": "MIT",
  "architecture": {
    "64bit": {
      "url": "https://github.com/${REPO}/releases/download/${TAG}/taut-${TAG}-x86_64-pc-windows-msvc.zip",
      "hash": "${SHA_X64}"
    },
    "arm64": {
      "url": "https://github.com/${REPO}/releases/download/${TAG}/taut-${TAG}-aarch64-pc-windows-msvc.zip",
      "hash": "${SHA_ARM64}"
    },
    "32bit": {
      "url": "https://github.com/${REPO}/releases/download/${TAG}/taut-${TAG}-i686-pc-windows-msvc.zip",
      "hash": "${SHA_X86}"
    }
  },
  "bin": [
    "bin\\\\taut.exe",
    "bin\\\\taut-llm.exe",
    "bin\\\\taut-dist.exe"
  ],
  "env_set": {
    "TAUT_STD_DIR": "\$dir\\\\share\\\\taut\\\\std"
  },
  "suggest": {
    "Z3 SMT Solver": "main/z3",
    "LLVM / Clang (for native AOT builds)": "main/llvm"
  },
  "checkver": {
    "github": "https://github.com/${REPO}"
  },
  "autoupdate": {
    "architecture": {
      "64bit": {
        "url": "https://github.com/${REPO}/releases/download/v\$version/taut-v\$version-x86_64-pc-windows-msvc.zip"
      },
      "arm64": {
        "url": "https://github.com/${REPO}/releases/download/v\$version/taut-v\$version-aarch64-pc-windows-msvc.zip"
      },
      "32bit": {
        "url": "https://github.com/${REPO}/releases/download/v\$version/taut-v\$version-i686-pc-windows-msvc.zip"
      }
    },
    "hash": {
      "url": "https://github.com/${REPO}/releases/download/v\$version/SHA256SUMS.txt"
    }
  }
}
EOF

echo "Generated Scoop manifest: ${OUT}"
