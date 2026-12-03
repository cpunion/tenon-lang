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

mkdir -p "${OUT_DIR}"

ZIP_NAME="taut-${TAG}-x86_64-pc-windows-msvc.zip"
SHA_WIN="$(awk -v f="${ZIP_NAME}" '$2 == f || $2 == ("*" f) { print toupper($1); exit }' "${SUMS}")"

cat > "${OUT_DIR}/TautLang.Taut.yaml" <<EOF
PackageIdentifier: TautLang.Taut
PackageVersion: ${VER}
DefaultLocale: en-US
ManifestType: version
ManifestVersion: 1.6.0
EOF

cat > "${OUT_DIR}/TautLang.Taut.installer.yaml" <<EOF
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
  - Architecture: x64
    InstallerUrl: https://github.com/${REPO}/releases/download/${TAG}/${ZIP_NAME}
    InstallerSha256: ${SHA_WIN}
ManifestType: installer
ManifestVersion: 1.6.0
EOF

cat > "${OUT_DIR}/TautLang.Taut.locale.en-US.yaml" <<EOF
PackageIdentifier: TautLang.Taut
PackageVersion: ${VER}
PackageLocale: en-US
Publisher: Taut Language
PublisherUrl: https://github.com/${REPO}
PublisherSupportUrl: https://github.com/${REPO}/issues
PackageName: Taut
PackageUrl: https://github.com/${REPO}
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
