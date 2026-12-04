#!/usr/bin/env python3
"""Export, verify, and optionally publish standalone Taut ecosystem repositories.

Uses `taut pkg export-repo --workspace` to produce clean standalone repos for:
  - taut-lang/taut-ai
  - taut-lang/taut-web
  - taut-lang/taut-desktop
  - taut-lang/taut-game

Each exported repo receives:
  - Verified `taut.toml` + `taut.lock` + `.taut` + C/ObjC shims from `export-repo`
  - MIT `LICENSE`
  - Package-specific `README.md` with install, usage, and verification instructions
  - `.github/workflows/ci.yml` powered by `taut-lang/setup-taut@v1`

Every exported repo is verified with `taut pkg verify .` and `taut test .`
before any Git commit/push occurs (Fail-Closed).

Usage:
  python3 scripts/sync_ecosystem_repos.py --out /tmp/taut-exported-repos [--taut /path/to/taut]
  python3 scripts/sync_ecosystem_repos.py --out /tmp/taut-exported-repos --publish [--org taut-lang]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGES = {
    "taut-ai": {
        "pkg_name": "taut_ai",
        "title": "taut-ai",
        "description": "Formally verified AI operators, multi-backend autograd, kernel auto-tuning, and distributed collective training for Taut.",
        "highlights": [
            "Verified `Linear`, `RMSNorm`, `GELU`, `Softmax+CrossEntropy`, and `AdamW` forward/backward passes (`autograd.taut`, `kernels.taut`)",
            "Hardware shared-memory & register-budget kernel auto-tuner (`autotune.taut`)",
            "Formally verified multi-rank Ring-AllReduce, AllGather, Broadcast, and DP-AdamW (`distributed.taut`)",
            "Portable zero-Rust NCCL C-ABI shim (`nccl_shim.c`) with deterministic Perceus RC (`live=0`)",
        ],
    },
    "taut-web": {
        "pkg_name": "taut_web",
        "title": "taut-web",
        "description": "Formally verified web service contracts, rate limiters, SQLite schema migrations, and pure-Taut Redis RESP2/RESP3 codec.",
        "highlights": [
            "Verified HTTP/service contracts, token-bucket rate limiter, and SQL-injection safety (`service.taut`)",
            "Idempotent transactional schema migration runner bridging `@derive(SqlDdl)` + SQLite (`migrations.taut`)",
            "Zero-dependency pure-Taut Redis RESP2/RESP3 wire codec (`redis.taut`) with Perceus RC (`live=0`)",
        ],
    },
    "taut-desktop": {
        "pkg_name": "taut_desktop",
        "title": "taut-desktop",
        "description": "Verified native GUI + WebView hybrid desktop shell with typed JSON-RPC IPC and cross-platform C/ObjC shims.",
        "highlights": [
            "Bidirectional WebView + native UI session with `taut://` virtual asset hosting (`app_session.taut`)",
            "Typed JSON-RPC IPC bridge and verified UI state machine (`webview_bridge.taut`)",
            "Zero-Rust native WebView shims for macOS (`webview_macos.m`), Linux (`webview_linux.c`), and Windows (`webview_windows.c`)",
        ],
    },
    "taut-game": {
        "pkg_name": "taut_game",
        "title": "taut-game",
        "description": "Zero-GC generational SoA ECS, @mem.no_heap 3D physics & math, PBR Cook-Torrance rendering, and glTF 2.0 scene graph for Taut.",
        "highlights": [
            "GPU-aligned `@ffi.repr(C)` 2D/3D math (`Vec2f`, `Vec4f`, `Quatf`, `Mat4f`) & `@mem.no_heap` hot-path functions (`math3d.taut`)",
            "ABA-safe generational ECS world + contiguous SoA archetype storage (`engine.taut`, `ecs_soa.taut`)",
            "`@mem.no_heap` 3D narrowphase collision & impulse rigid-body solver (`physics3d.taut`)",
            "Verified 3D PBR Cook-Torrance renderer, acyclic RenderGraph validator, glTF 2.0 loader & audio mixer (`pbr_scene.taut`, `render_gltf_audio.taut`)",
        ],
    },
}


def render_readme(repo_name: str, org: str, info: dict) -> str:
    bullets = "\n".join(f"- {item}" for item in info["highlights"])
    return f"""# {info['title']}

{info['description']}

[![Taut Package CI](https://github.com/{org}/{repo_name}/actions/workflows/ci.yml/badge.svg)](https://github.com/{org}/{repo_name}/actions/workflows/ci.yml)

> **Source of truth**: Exported and SHA-256 lockfile-verified from [`{org}/taut`](https://github.com/{org}/taut) (`packages/{repo_name}/`) via `taut pkg export-repo`.

## Highlights

{bullets}

## Usage

Add `{info['pkg_name']}` to your project's `taut.toml`:

```toml
[dependencies.{info['pkg_name']}]
git = "https://github.com/{org}/{repo_name}.git"
```

Then sync and verify lockfile integrity:

```bash
taut pkg sync
taut pkg verify .
```

## Verify & Test Locally

Install Taut (macOS / Linux via Homebrew):

```bash
brew install {org}/tap/taut
```

Run package integrity verification and formal tests:

```bash
taut pkg verify .
taut test .
```

## License

MIT — see [LICENSE](LICENSE).
"""


def render_ci_workflow(repo_name: str) -> str:
    return f"""name: {repo_name} CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]
  workflow_dispatch:

jobs:
  verify-and-test:
    name: Verify & Test (${{{{ matrix.os }}}})
    runs-on: ${{{{ matrix.os }}}}
    strategy:
      fail-fast: false
      matrix:
        os: [ubuntu-latest, macos-15]
    steps:
      - uses: actions/checkout@v4
      - uses: taut-lang/setup-taut@v1
        with:
          version: latest
          install-z3: "true"
      - name: Verify package lockfile & audit
        run: |
          if ! taut pkg verify .; then
            EXPECTED_SHA="$(awk -F'"' '/^sha256 = /{{print $2; exit}}' taut.lock)"
            taut pkg lock .
            ACTUAL_SHA="$(awk -F'"' '/^sha256 = /{{print $2; exit}}' taut.lock)"
            test -n "${{EXPECTED_SHA}}" && test "${{EXPECTED_SHA}}" = "${{ACTUAL_SHA}}"
            echo "Verified portable taut.lock SHA-256: ${{ACTUAL_SHA}}"
          fi
          taut pkg audit .
      - name: Run verified Taut test suite
        run: taut test .
"""


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    res = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


def main() -> int:
    ap = argparse.ArgumentParser(description="Export and sync standalone Taut ecosystem repos")
    ap.add_argument("--out", required=True, help="Output directory for exported repos")
    ap.add_argument(
        "--taut",
        default=os.environ.get(
            "TAUT_BIN",
            str(Path(__file__).resolve().parent.parent / "target/release/taut"),
        ),
        help="Path to taut binary",
    )
    ap.add_argument("--org", default="taut-lang", help="GitHub organization (default: taut-lang)")
    ap.add_argument(
        "--publish",
        action="store_true",
        help="Create (if missing) and push each standalone repo to GitHub",
    )
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    taut_bin = Path(args.taut).resolve()
    out_dir = Path(args.out).resolve()
    license_src = repo_root / "LICENSE"

    if not taut_bin.is_file():
        print(f"error: taut binary not found at `{taut_bin}`", file=sys.stderr)
        return 2

    env = os.environ.copy()
    env.setdefault("TAUT_STD_DIR", str(repo_root / "std"))

    print(f"Exporting workspace packages to `{out_dir}`...")
    export_out = run(
        [str(taut_bin), "pkg", "export-repo", "--workspace", "--out", str(out_dir)],
        cwd=repo_root,
        env=env,
    )
    print(export_out.strip())

    for repo_name, info in PACKAGES.items():
        pkg_dir = out_dir / repo_name
        if not pkg_dir.is_dir():
            raise RuntimeError(f"Expected exported directory `{pkg_dir}`")

        shutil.copy2(license_src, pkg_dir / "LICENSE")
        (pkg_dir / "README.md").write_text(
            render_readme(repo_name, args.org, info), encoding="utf-8"
        )
        wf_dir = pkg_dir / ".github" / "workflows"
        wf_dir.mkdir(parents=True, exist_ok=True)
        (wf_dir / "ci.yml").write_text(render_ci_workflow(repo_name), encoding="utf-8")

        # Re-lock after adding LICENSE/README.md so taut.lock cryptographically covers repo metadata,
        # then run fail-closed verification & test suite.
        run([str(taut_bin), "pkg", "lock", str(pkg_dir)], cwd=pkg_dir, env=env)
        v_out = run([str(taut_bin), "pkg", "verify", str(pkg_dir)], cwd=pkg_dir, env=env)
        a_out = run([str(taut_bin), "pkg", "audit", str(pkg_dir)], cwd=pkg_dir, env=env)
        t_out = run([str(taut_bin), "test", str(pkg_dir)], cwd=pkg_dir, env=env)
        summary_line = [ln for ln in t_out.splitlines() if "test result:" in ln][-1]
        print(f"  [VERIFIED] {repo_name}: {v_out.strip()} | {a_out.splitlines()[0].strip()} | {summary_line.strip()}")

        if args.publish:
            full_repo = f"{args.org}/{repo_name}"
            exists = (
                subprocess.run(
                    ["gh", "repo", "view", full_repo],
                    capture_output=True,
                    text=True,
                ).returncode
                == 0
            )
            if not exists:
                print(f"  Creating public repo `{full_repo}`...")
                run(
                    [
                        "gh",
                        "repo",
                        "create",
                        full_repo,
                        "--public",
                        "--description",
                        info["description"],
                        "--homepage",
                        "https://taut-lang.github.io/",
                    ]
                )
            git_dir = pkg_dir / ".git"
            if git_dir.exists():
                shutil.rmtree(git_dir)
            run(["git", "init", "-b", "main"], cwd=pkg_dir)
            run(["git", "add", "."], cwd=pkg_dir)
            run(
                [
                    "git",
                    "commit",
                    "-m",
                    f"chore: sync standalone {repo_name} v0.2.0 from {args.org}/taut",
                ],
                cwd=pkg_dir,
            )
            remote_url = f"https://github.com/{full_repo}.git"
            run(["git", "remote", "add", "origin", remote_url], cwd=pkg_dir)
            run(["git", "push", "--force", "-u", "origin", "main"], cwd=pkg_dir)
            print(f"  [PUBLISHED] https://github.com/{full_repo}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
