#!/usr/bin/env bash
# Generates a release-ready Homebrew formula (taut.rb) populated with exact SHA-256 sums.
# Usage:
#   update-homebrew.sh <tag> <sha256sums_file> <github_repo> <out_rb>
set -euo pipefail

TAG="$1"
SUMS="$2"
REPO="$3"
OUT="$4"
VER="${TAG#v}"

sha_for() {
  awk -v f="$1" '$2 == f || $2 == ("*" f) { print $1; exit }' "${SUMS}"
}

SHA_MAC_ARM="$(sha_for "taut-${TAG}-aarch64-apple-darwin.tar.gz")"
SHA_MAC_X64="$(sha_for "taut-${TAG}-x86_64-apple-darwin.tar.gz")"
SHA_LIN_ARM="$(sha_for "taut-${TAG}-aarch64-unknown-linux-gnu.tar.gz")"
SHA_LIN_X64="$(sha_for "taut-${TAG}-x86_64-unknown-linux-gnu.tar.gz")"

cat > "${OUT}" <<EOF
class Taut < Formula
  desc "Zero-GC systems, GPU, and AI programming language with progressive formal verification"
  homepage "https://taut-lang.github.io/"
  version "${VER}"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/${REPO}/releases/download/${TAG}/taut-${TAG}-aarch64-apple-darwin.tar.gz"
      sha256 "${SHA_MAC_ARM}"
    else
      url "https://github.com/${REPO}/releases/download/${TAG}/taut-${TAG}-x86_64-apple-darwin.tar.gz"
      sha256 "${SHA_MAC_X64}"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/${REPO}/releases/download/${TAG}/taut-${TAG}-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "${SHA_LIN_ARM}"
    else
      url "https://github.com/${REPO}/releases/download/${TAG}/taut-${TAG}-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "${SHA_LIN_X64}"
    end
  end

  depends_on "z3" => :recommended

  def install
    bin.install "bin/taut", "bin/taut-llm", "bin/taut-dist"
    (share/"taut").install "share/taut/std"
  end

  def caveats
    <<~EOS
      Taut's standard library is installed at:
        #{HOMEBREW_PREFIX}/share/taut/std
      and is discovered automatically by \`taut\`.
      For LLVM AOT builds (\`taut build\`), install llvm: \`brew install llvm\`.
    EOS
  end

  test do
    assert_match "${VER%%-*}", shell_output("#{bin}/taut --version")
    (testpath/"percent.taut").write <<~TN
      pub type Percent = Int where 0 <= self && self <= 100
      pub pure fn remaining(used Percent) Percent { 100 - used }
      pub fn main() Int { remaining(42) }
    TN
    system bin/"taut", "check", testpath/"percent.taut"
  end
end
EOF

echo "Generated Homebrew formula: ${OUT}"
