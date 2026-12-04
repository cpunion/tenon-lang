#!/usr/bin/env bash
# Generates WinGet 1.6 manifests (version, installer, locale) for TautLang.Taut.
# Usage:
#   generate-winget.sh <tag> <sha256sums_file> <github_repo> <out_dir>
set -euo pipefail

TAG="$1"
SUMS="$2"
REPO="$3"
OUT_DIR="$4"
VER="${TAG#v}"
RELEASE_DATE="${TAUT_RELEASE_DATE:-$(date -u +%Y-%m-%d)}"

mkdir -p "${OUT_DIR}"

sha_for() {
  awk -v f="$1" '$2 == f || $2 == ("*" f) { print toupper($1); exit }' "${SUMS}"
}

cat > "${OUT_DIR}/TautLang.Taut.yaml" <<EOF
# Created using Taut release automation
# yaml-language-server: \$schema=https://aka.ms/winget-manifest.version.1.6.0.schema.json

PackageIdentifier: TautLang.Taut
PackageVersion: ${VER}
DefaultLocale: en-US
ManifestType: version
ManifestVersion: 1.6.0
EOF

{
  cat <<EOF
# Created using Taut release automation
# yaml-language-server: \$schema=https://aka.ms/winget-manifest.installer.1.6.0.schema.json

PackageIdentifier: TautLang.Taut
PackageVersion: ${VER}
InstallerType: zip
NestedInstallerType: portable
NestedInstallerFiles:
  - RelativeFilePath: bin\\taut.exe
    PortableCommandAlias: taut
  - RelativeFilePath: bin\\taut-llm.exe
    PortableCommandAlias: taut-llm
  - RelativeFilePath: bin\\taut-dist.exe
    PortableCommandAlias: taut-dist
Installers:
EOF
  for pair in \
    "x64:x86_64-pc-windows-msvc" \
    "arm64:aarch64-pc-windows-msvc" \
    "x86:i686-pc-windows-msvc"; do
    ARCH="${pair%%:*}"
    TRIPLE="${pair#*:}"
    ZIP_NAME="taut-${TAG}-${TRIPLE}.zip"
    SHA="$(sha_for "${ZIP_NAME}")"
    if [ -n "${SHA}" ]; then
      cat <<EOF
  - Architecture: ${ARCH}
    InstallerUrl: https://github.com/${REPO}/releases/download/${TAG}/${ZIP_NAME}
    InstallerSha256: ${SHA}
EOF
    fi
  done
  cat <<EOF
ReleaseDate: ${RELEASE_DATE}
ManifestType: installer
ManifestVersion: 1.6.0
EOF
} > "${OUT_DIR}/TautLang.Taut.installer.yaml"

cat > "${OUT_DIR}/TautLang.Taut.locale.en-US.yaml" <<EOF
# Created using Taut release automation
# yaml-language-server: \$schema=https://aka.ms/winget-manifest.defaultLocale.1.6.0.schema.json

PackageIdentifier: TautLang.Taut
PackageVersion: ${VER}
PackageLocale: en-US
Publisher: Taut Language
PublisherUrl: https://taut-lang.github.io/
PublisherSupportUrl: https://github.com/${REPO}/issues
PackageName: Taut
PackageUrl: https://taut-lang.github.io/
License: MIT
LicenseUrl: https://github.com/${REPO}/blob/main/LICENSE
ShortDescription: Zero-GC systems, GPU, and AI programming language with progressive formal verification
Description: Taut combines zero-GC Perceus systems performance, single-source GPU kernels, refinement types, executable StateMachine model checking, and erased ghost fields in one unified compiler.
Tags:
  - compiler
  - programming-language
  - formal-verification
  - gpu
  - systems
ReleaseNotesUrl: https://github.com/${REPO}/releases/tag/${TAG}
ManifestType: defaultLocale
ManifestVersion: 1.6.0
EOF

echo "Generated WinGet manifests in ${OUT_DIR}"
