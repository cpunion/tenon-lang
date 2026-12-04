# Source-built formula template for submission to `Homebrew/homebrew-core`
# (Formula/t/taut.rb) on the next tagged release (e.g., v0.2.0).
#
# Before opening the PR against Homebrew/homebrew-core:
#   1. Replace `url` with the final tagged release tarball URL and update `sha256`.
#   2. Validate locally with:
#        brew audit --new --strict --online Formula/t/taut.rb
#        brew install --build-from-source Formula/t/taut.rb
#        brew test taut
class Taut < Formula
  desc "Statically verified systems and AI language with zero-GC memory safety"
  homepage "https://taut-lang.github.io/"
  url "https://github.com/taut-lang/taut/archive/refs/tags/v0.2.0.tar.gz"
  sha256 "e45f30924679629e82a3a484c12859f1ac1fa678f0378bf9b622e4c12cc303cb"
  license "MIT"
  head "https://github.com/taut-lang/taut.git", branch: "main"

  depends_on "rust" => :build
  depends_on "z3"

  uses_from_macos "curl"
  uses_from_macos "sqlite"

  on_linux do
    depends_on "llvm"
    depends_on "openssl@3"
  end

  def install
    system "cargo", "install", *std_cargo_args(path: "crates/taut-cli")
    system "cargo", "install", *std_cargo_args(path: "crates/taut-llm")
    system "cargo", "install", *std_cargo_args(path: "crates/taut-dist")

    # Install Taut standard library into share/taut/std (auto-discovered by `taut` via ../share/taut/std)
    pkgshare.install "std"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/taut --version")

    (testpath/"percent.taut").write <<~TAUT
      import std.core.types
      import std.math

      pub type Percent = Int where 0 <= self && self <= 100

      pub pure fn remaining(used Percent) types.NonNegative {
          math.min(100 - used, 100)
      }

      pub fn main() Int {
          print(remaining(42))
          0
      }
    TAUT

    assert_match "PASS", shell_output("#{bin}/taut check #{testpath}/percent.taut")
    assert_match "58", shell_output("#{bin}/taut run #{testpath}/percent.taut")
  end
end
