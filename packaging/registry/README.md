# Taut Git-Backed Package Registry Index

Taut packages are distributed as independent Git repositories with SHA-256 lockfile verification (`taut.lock`), zero central runtime dependency, and fail-closed `taut pkg verify .` / `taut pkg audit .` checks.

## Official Ecosystem Packages

| Package | Repository | Description |
| --- | --- | --- |
| `taut_ai` | `https://github.com/taut-lang/taut-ai` | Verified AI operators, autograd, kernel auto-tuner, Ring-AllReduce & NCCL C-ABI shim |
| `taut_web` | `https://github.com/taut-lang/taut-web` | Verified HTTP service contracts, token-bucket limiter, SQLite migrations & pure-Taut Redis codec |
| `taut_desktop` | `https://github.com/taut-lang/taut-desktop` | Native GUI + WebView hybrid desktop shell with typed JSON-RPC IPC and macOS/Linux/Windows shims |
| `taut_game` | `https://github.com/taut-lang/taut-game` | Zero-GC generational SoA ECS, `@mem.no_heap` 3D physics, Cook-Torrance PBR & glTF 2.0 loader |

## Consuming Packages

Add any package to your project's `taut.toml`:

```toml
[dependencies.taut_web]
git = "https://github.com/taut-lang/taut-web.git"
```

Then fetch, lock, and verify:

```bash
taut pkg sync
taut pkg verify .
taut pkg audit .
```

## Static Index Schema (`index.json`)

`packaging/registry/index.json` lists official package coordinates, supported Taut toolchain minimums, and Git repository endpoints for IDE tooling, mirror proxies, and `taut pkg` discovery.

## Publishing / Syncing Official Packages

From the `taut-lang/taut` workspace root:

```bash
python3 scripts/sync_ecosystem_repos.py --out /tmp/taut-exported-repos --taut target/release/taut --publish
```
