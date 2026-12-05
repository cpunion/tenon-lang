class Taut < Formula
  desc "Zero-GC systems, GPU, and AI programming language with progressive formal verification"
  homepage "https://taut-lang.github.io/"
  version "0.4.0"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/taut-lang/taut/releases/download/v0.4.0/taut-v0.4.0-aarch64-apple-darwin.tar.gz"
      sha256 "0958e8a1f61e3409f03d2b1db36efe592b861e5028c264008e8bbec4d03dba49"
    else
      url "https://github.com/taut-lang/taut/releases/download/v0.4.0/taut-v0.4.0-x86_64-apple-darwin.tar.gz"
      sha256 "0293a4a052a28c8fdf4d323a74c5de1fb998ba2f7d715bbb00335da132fb1cc6"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/taut-lang/taut/releases/download/v0.4.0/taut-v0.4.0-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "6827644eec044e4875fa01a82a28a04f3c82ce49de24939726bd0a6e2d11d41e"
    else
      url "https://github.com/taut-lang/taut/releases/download/v0.4.0/taut-v0.4.0-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "5ab88380609570d163257df239c91564895d23cf04f5eae03e807551b528d584"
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
    assert_match "0.4.0", shell_output("#{bin}/taut --version")
    (testpath/"percent.taut").write <<~TN
      pub type Percent = Int where 0 <= self && self <= 100
      pub pure fn remaining(used Percent) Percent { 100 - used }
      pub fn main() Int { remaining(42) }
    TN
    system bin/"taut", "check", testpath/"percent.taut"
  end
end
