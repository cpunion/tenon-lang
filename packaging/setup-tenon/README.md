# `tenon-lang/setup-tenon`

GitHub Action to install a SHA-256 verified **Tenon** compiler toolchain (`tenon`, `tenon-llm`, `tenon-dist`, and `std/`) on Linux (x64 & ARM64), macOS (ARM64 & x64), and Windows (x64), with optional Z3 & LLVM setup.

> **Standalone-ready mirror**: This directory is kept in sync with `.github/actions/setup-tenon/action.yml` so it can be split directly into a dedicated `tenon-lang/setup-tenon` repository (`uses: tenon-lang/setup-tenon@v1`) once the `tenon-lang` GitHub organization is created.

## Usage

```yaml
name: Verify Tenon

on: [push, pull_request]

jobs:
  verify:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: cpunion/tenon-lang/.github/actions/setup-tenon@main
        # After org migration: uses: tenon-lang/setup-tenon@v1
        with:
          version: v0.1.0-alpha.1   # or "latest"
          install-z3: "true"        # optional L1 SMT solver (default: true)
          install-llvm: "false"     # optional LLVM/Clang for `tenon build` (default: false)
      - run: tenon check src/main.tn
      - run: tenon test .
```

## Inputs

| Input | Default | Description |
|---|---|---|
| `version` | `latest` | Release tag (`v0.1.0-alpha.1`) or `latest` |
| `repo` | `cpunion/tenon-lang` | GitHub repo hosting release assets (`tenon-lang/tenon` after migration) |
| `install-z3` | `true` | Install Z3 SMT solver for L1 verification |
| `install-llvm` | `false` | Install LLVM/Clang for native AOT builds |
| `token` | `${{ github.token }}` | Token used for GitHub Releases API lookup |

## Outputs

| Output | Description |
|---|---|
| `version` | Resolved Tenon release tag |
| `tenon-path` | Absolute path to installed `tenon` binary |
| `std-dir` | Installed `TENON_STD_DIR` path |
