#!/usr/bin/env bash
# Generates WinGet 1.6 manifests (version, installer, locale) for TenonLang.Tenon.
# Usage:
#   generate-winget.sh <tag> <sha256sums_file> <github_repo> <out_dir>
set -euo pipefail

TAG="$1"
SUMS="$2"
REPO="$3"
OUT_DIR="$4"
VER="${TAG#v}"

mkdir -p "${OUT_DIR}"

ZIP_NAME="tenon-${TAG}-x86_64-pc-windows-msvc.zip"
SHA_WIN="$(awk -v f="${ZIP_NAME}" '$2 == f || $2 == ("*" f) { print toupper($1); exit }' "${SUMS}")"

cat > "${OUT_DIR}/TenonLang.Tenon.yaml" <<EOF
PackageIdentifier: TenonLang.Tenon
PackageVersion: ${VER}
DefaultLocale: en-US
ManifestType: version
ManifestVersion: 1.6.0
EOF

cat > "${OUT_DIR}/TenonLang.Tenon.installer.yaml" <<EOF
PackageIdentifier: TenonLang.Tenon
PackageVersion: ${VER}
InstallerType: zip
NestedInstallerType: portable
NestedInstallerFiles:
  - RelativeFilePath: bin\\tenon.exe
    PortableCommandAlias: tenon
  - RelativeFilePath: bin\\tenon-llm.exe
    PortableCommandAlias: tenon-llm
  - RelativeFilePath: bin\\tenon-dist.exe
    PortableCommandAlias: tenon-dist
Installers:
  - Architecture: x64
    InstallerUrl: https://github.com/${REPO}/releases/download/${TAG}/${ZIP_NAME}
    InstallerSha256: ${SHA_WIN}
ManifestType: installer
ManifestVersion: 1.6.0
EOF

cat > "${OUT_DIR}/TenonLang.Tenon.locale.en-US.yaml" <<EOF
PackageIdentifier: TenonLang.Tenon
PackageVersion: ${VER}
PackageLocale: en-US
Publisher: Tenon Language
PublisherUrl: https://github.com/${REPO}
PublisherSupportUrl: https://github.com/${REPO}/issues
PackageName: Tenon
PackageUrl: https://github.com/${REPO}
License: MIT
LicenseUrl: https://github.com/${REPO}/blob/main/LICENSE
ShortDescription: Zero-GC systems, GPU, and AI programming language with progressive formal verification
Description: Tenon combines zero-GC Perceus systems performance, single-source GPU kernels, refinement types, executable StateMachine model checking, and erased ghost fields in one unified compiler.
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
