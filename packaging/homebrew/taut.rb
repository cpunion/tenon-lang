class Taut < Formula
  desc "Zero-GC systems, GPU, and AI programming language with progressive formal verification"
  homepage "https://taut-lang.github.io/"
  version "0.3.0"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/taut-lang/taut/releases/download/v0.3.0/taut-v0.3.0-aarch64-apple-darwin.tar.gz"
      sha256 "54d78e0755ec48c1307b1238df6e6420bfe96f624ecb02a16ffb67a8c411d2f6"
    else
      url "https://github.com/taut-lang/taut/releases/download/v0.3.0/taut-v0.3.0-x86_64-apple-darwin.tar.gz"
      sha256 "0cf6620d5025ecd1e2d7ea2791a0ef7235e3af0978b3279c4d737ef563faed63"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/taut-lang/taut/releases/download/v0.3.0/taut-v0.3.0-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "60d1d673bac306d1093dd447a319892503aa2731ff0058772ba40a25a6a53314"
    else
      url "https://github.com/taut-lang/taut/releases/download/v0.3.0/taut-v0.3.0-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "e1fd7cd3c8d5889f0ea105bba4ee0278b3df674fcbda0cf225f074f34be4e46b"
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
      and is discovered automatically by `taut`.
      For LLVM AOT builds (`taut build`), install llvm: `brew install llvm`.
    EOS
  end

  test do
    assert_match "0.3.0", shell_output("#{bin}/taut --version")
    (testpath/"percent.taut").write <<~TN
      pub type Percent = Int where 0 <= self && self <= 100
      pub pure fn remaining(used Percent) Percent { 100 - used }
      pub fn main() Int { remaining(42) }
    TN
    system bin/"taut", "check", testpath/"percent.taut"
  end
end
