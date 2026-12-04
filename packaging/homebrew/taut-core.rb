# Source-built formula template for `Homebrew/homebrew-core` (`Formula/t/taut.rb`).
#
# Validate locally with:
#   brew style Formula/t/taut.rb
#   HOMEBREW_NO_INSTALL_FROM_API=1 brew install --build-from-source taut
#   brew test taut
#   brew linkage --test taut
#   brew audit --strict --new taut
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

  deny_network_access!

  def fetch
    # Note: remove `cargo generate-lockfile` starting from v0.3.0+ once Cargo.lock is in release tarballs.
    system "cargo", "generate-lockfile" unless (buildpath/"Cargo.lock").exist?
    system "cargo", "fetch", *std_cargo_fetch_args
  end

  def install
    system "cargo", "install", *std_cargo_args(path: "crates/taut-cli")
    system "cargo", "install", *std_cargo_args(path: "crates/taut-llm")
    system "cargo", "install", *std_cargo_args(path: "crates/taut-dist")

    pkgshare.install "std"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/taut --version")

    (testpath/"percent.taut").write <<~TAUT
      import std.core.types

      pub type Percent = Int where 0 <= self && self <= 100

      pub pure fn remaining(used Percent) types.NonNegative {
        100 - used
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
