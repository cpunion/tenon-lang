#!/usr/bin/env bash
# Generates a release-ready Arch Linux AUR PKGBUILD populated with exact SHA-256 sums.
# Usage:
#   generate-aur.sh <tag> <sha256sums_file> <github_repo> <out_pkgbuild>
set -euo pipefail

TAG="$1"
SUMS="$2"
REPO="$3"
OUT="$4"
VER="${TAG#v}"

sha_for() {
  awk -v f="$1" '$2 == f || $2 == ("*" f) { print $1; exit }' "${SUMS}"
}

SHA_X64="$(sha_for "taut-${TAG}-x86_64-unknown-linux-gnu.tar.gz")"
SHA_ARM64="$(sha_for "taut-${TAG}-aarch64-unknown-linux-gnu.tar.gz")"

mkdir -p "$(dirname "${OUT}")"
cat > "${OUT}" <<EOF
# Maintainer: Taut Language Team <maintainers@taut-lang.org>
pkgname=taut-bin
pkgver=${VER}
pkgrel=1
pkgdesc="Zero-GC systems, GPU, and AI programming language with progressive formal verification"
arch=('x86_64' 'aarch64')
url="https://taut-lang.github.io/"
license=('MIT')
optdepends=(
  'z3: L1 SMT verification solver for non-linear refinement proofs'
  'clang: LLVM AOT native binary compilation (taut build)'
  'lldb: DWARF source-level debugging with editors/lldb_taut.py'
)
provides=('taut')
conflicts=('taut')
source_x86_64=("https://github.com/${REPO}/releases/download/${TAG}/taut-${TAG}-x86_64-unknown-linux-gnu.tar.gz")
source_aarch64=("https://github.com/${REPO}/releases/download/${TAG}/taut-${TAG}-aarch64-unknown-linux-gnu.tar.gz")
sha256sums_x86_64=('${SHA_X64}')
sha256sums_aarch64=('${SHA_ARM64}')

package() {
  local triple
  if [[ "\$CARCH" == "aarch64" ]]; then
    triple="aarch64-unknown-linux-gnu"
  else
    triple="x86_64-unknown-linux-gnu"
  fi
  cd "\${srcdir}/taut-${TAG}-\${triple}"
  install -Dm755 bin/taut "\${pkgdir}/usr/bin/taut"
  install -Dm755 bin/taut-llm "\${pkgdir}/usr/bin/taut-llm"
  install -Dm755 bin/taut-dist "\${pkgdir}/usr/bin/taut-dist"
  install -dm755 "\${pkgdir}/usr/share/taut"
  cp -a share/taut/std "\${pkgdir}/usr/share/taut/std"
  install -Dm644 LICENSE "\${pkgdir}/usr/share/licenses/\${pkgname}/LICENSE"
}
EOF

echo "Generated AUR PKGBUILD: ${OUT}"
