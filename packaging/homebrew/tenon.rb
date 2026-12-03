class Tenon < Formula
  desc "Zero-GC systems, GPU, and AI programming language with progressive formal verification"
  homepage "https://cpunion.github.io/tenon-lang/"
  version "0.1.0-alpha.1"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/cpunion/tenon-lang/releases/download/v0.1.0-alpha.1/tenon-v0.1.0-alpha.1-aarch64-apple-darwin.tar.gz"
      sha256 "REPLACE_WITH_SHA256_DARWIN_ARM64"
    else
      url "https://github.com/cpunion/tenon-lang/releases/download/v0.1.0-alpha.1/tenon-v0.1.0-alpha.1-x86_64-apple-darwin.tar.gz"
      sha256 "REPLACE_WITH_SHA256_DARWIN_X64"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/cpunion/tenon-lang/releases/download/v0.1.0-alpha.1/tenon-v0.1.0-alpha.1-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "REPLACE_WITH_SHA256_LINUX_ARM64"
    else
      url "https://github.com/cpunion/tenon-lang/releases/download/v0.1.0-alpha.1/tenon-v0.1.0-alpha.1-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "REPLACE_WITH_SHA256_LINUX_X64"
    end
  end

  depends_on "z3" => :recommended

  def install
    bin.install "bin/tenon", "bin/tenon-llm", "bin/tenon-dist"
    (share/"tenon").install "share/tenon/std"
  end

  def caveats
    <<~EOS
      Tenon's standard library is installed at:
        #{HOMEBREW_PREFIX}/share/tenon/std
      and is discovered automatically by `tenon`.
      For LLVM AOT builds (`tenon build`), install llvm: `brew install llvm`.
    EOS
  end

  test do
    assert_match version.to_s.split("-").first, shell_output("#{bin}/tenon --version")
    (testpath/"percent.tn").write <<~TN
      pub type Percent = Int where 0 <= self && self <= 100
      pub pure fn remaining(used Percent) Percent { 100 - used }
      pub fn main() Int { remaining(42) }
    TN
    system bin/"tenon", "check", testpath/"percent.tn"
  end
end
