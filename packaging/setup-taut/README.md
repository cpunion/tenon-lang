# `taut-lang/setup-taut`

GitHub Action to install a SHA-256 verified **Taut** compiler toolchain (`taut`, `taut-llm`, `taut-dist`, and `std/`) on Linux (x64 & ARM64), macOS (ARM64 & x64), and Windows (x64), with optional Z3 & LLVM setup.

> **Standalone-ready mirror**: This directory is kept in sync with `.github/actions/setup-taut/action.yml` so it can be split directly into a dedicated `taut-lang/setup-taut` repository (`uses: taut-lang/setup-taut@v1`) once the `taut-lang` GitHub organization is created.

## Usage

```yaml
name: Verify Taut

on: [push, pull_request]

jobs:
  verify:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: taut-lang/taut/.github/actions/setup-taut@main
        # After org migration: uses: taut-lang/setup-taut@v1
        with:
          version: v0.1.0-alpha.1   # or "latest"
          install-z3: "true"        # optional L1 SMT solver (default: true)
          install-llvm: "false"     # optional LLVM/Clang for `taut build` (default: false)
      - run: taut check src/main.taut
      - run: taut test .
```

## Inputs

| Input | Default | Description |
|---|---|---|
| `version` | `latest` | Release tag (`v0.1.0-alpha.1`) or `latest` |
| `repo` | `taut-lang/taut` | GitHub repo hosting release assets (`taut-lang/taut` after migration) |
| `install-z3` | `true` | Install Z3 SMT solver for L1 verification |
| `install-llvm` | `false` | Install LLVM/Clang for native AOT builds |
| `token` | `${{ github.token }}` | Token used for GitHub Releases API lookup |

## Outputs

| Output | Description |
|---|---|
| `version` | Resolved Taut release tag |
| `taut-path` | Absolute path to installed `taut` binary |
| `std-dir` | Installed `TAUT_STD_DIR` path |
