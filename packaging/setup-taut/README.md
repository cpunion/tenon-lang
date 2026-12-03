# `taut-lang/setup-taut`

GitHub Action to install a SHA-256 verified **Taut** compiler toolchain (`taut`, `taut-llm`, `taut-dist`, and `std/`) across all 9 release targets — Linux (`x64`, `ARM64`, `x86`, `ARMv7`), macOS (`ARM64`, `x64`), and Windows (`x64`, `ARM64`, `x86`) — with optional Z3 & LLVM setup.

## Usage

```yaml
name: Verify Taut

on: [push, pull_request]

jobs:
  verify:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: taut-lang/setup-taut@v1
        with:
          version: v0.1.0   # or "latest"
          install-z3: "true"        # optional L1 SMT solver (default: true)
          install-llvm: "false"     # optional LLVM/Clang for `taut build` (default: false)
      - run: taut check src/main.taut
      - run: taut test .
```

## Inputs

| Input | Default | Description |
|---|---|---|
| `version` | `latest` | Release tag (`v0.1.0`) or `latest` |
| `repo` | `taut-lang/taut` | GitHub repo hosting release assets |
| `install-z3` | `true` | Install Z3 SMT solver for L1 verification |
| `install-llvm` | `false` | Install LLVM/Clang for native AOT builds |
| `token` | `${{ github.token }}` | Token used for GitHub Releases API lookup |

## Outputs

| Output | Description |
|---|---|
| `version` | Resolved Taut release tag |
| `taut-path` | Absolute path to installed `taut` binary |
| `std-dir` | Installed `TAUT_STD_DIR` path |
