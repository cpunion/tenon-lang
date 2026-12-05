#!/usr/bin/env bash
# Verifies version, packaging manifest, VS Code extension & registry index alignment
# across the Taut monorepo before tagging a release (e.g. v0.3.1).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WS_VER="$(awk -F'"' '/^\[workspace\.package\]/{in_ws=1;next} /^\[/{in_ws=0} in_ws && /^version *= *"/ { print $2; exit }' "$ROOT/Cargo.toml")"
EXPECTED_VER="${1:-$WS_VER}"

echo "=== Taut Ecosystem & Packaging Sync Check (version=$EXPECTED_VER) ==="
FAIL=0

check_eq() {
  local label="$1" got="$2" want="$3"
  if [ "$got" != "$want" ]; then
    echo "FAIL: $label version mismatch (got '$got', expected '$want')"
    FAIL=1
  else
    echo "  OK  $label = $got"
  fi
}

# 1. Root workspace version & all member crates inherit or match it
check_eq "Cargo.toml [workspace.package]" "$WS_VER" "$EXPECTED_VER"
for toml in "$ROOT"/crates/*/Cargo.toml; do
  crate="$(basename "$(dirname "$toml")")"
  if grep -q '^version\.workspace *= *true' "$toml"; then
    echo "  OK  crates/$crate/Cargo.toml = workspace ($WS_VER)"
  else
    ver="$(awk -F'"' '/^version *= *"/ { print $2; exit }' "$toml")"
    check_eq "crates/$crate/Cargo.toml" "$ver" "$EXPECTED_VER"
  fi
done

# 2. VS Code extension manifest & entry point
VSCODE_VER="$(python3 -c "import json; d=json.load(open('$ROOT/editors/vscode/package.json')); assert d['main']=='./client.js'; print(d['version'])")"
check_eq "editors/vscode/package.json" "$VSCODE_VER" "$EXPECTED_VER"
if [ ! -f "$ROOT/editors/vscode/client.js" ] || [ ! -f "$ROOT/editors/vscode/.vscodeignore" ]; then
  echo "FAIL: editors/vscode missing client.js or .vscodeignore"
  FAIL=1
fi

# 3. Packaging manifests (Homebrew, Scoop, AUR)
HB_VER="$(awk -F'"' '/^  version "/ { print $2; exit }' "$ROOT/packaging/homebrew/taut.rb")"
check_eq "packaging/homebrew/taut.rb" "$HB_VER" "$EXPECTED_VER"

SCOOP_VER="$(python3 -c "import json; print(json.load(open('$ROOT/packaging/scoop/taut.json'))['version'])")"
check_eq "packaging/scoop/taut.json" "$SCOOP_VER" "$EXPECTED_VER"

AUR_VER="$(awk -F'=' '/^pkgver=/ { print $2; exit }' "$ROOT/packaging/aur/PKGBUILD")"
check_eq "packaging/aur/PKGBUILD" "$AUR_VER" "$EXPECTED_VER"

# 4. Registry index JSON schema & standalone ecosystem package entries
python3 - "$ROOT/packaging/registry/index.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
assert data.get("schema_version") == 1, "bad schema_version"
pkgs = {p["name"]: p for p in data.get("packages", [])}
for req in ("taut_ai", "taut_web", "taut_desktop", "taut_game"):
    assert req in pkgs, f"missing ecosystem package {req} in registry index"
    p = pkgs[req]
    for k in ("repo", "version", "license", "min_taut", "description"):
        assert p.get(k), f"package {req} missing field {k}"
print(f"  OK  packaging/registry/index.json ({len(pkgs)} packages validated)")
PY

# 5. CHANGELOG documents current version
if ! grep -q "\[v${EXPECTED_VER}\]" "$ROOT/CHANGELOG.md"; then
  echo "FAIL: CHANGELOG.md missing entry for [v${EXPECTED_VER}]"
  FAIL=1
else
  echo "  OK  CHANGELOG.md mentions [v${EXPECTED_VER}]"
fi

if [ "$FAIL" -ne 0 ]; then
  echo "=== ECOSYSTEM SYNC CHECK FAILED ==="
  exit 1
fi
echo "=== ECOSYSTEM SYNC CHECK PASSED (100% ALIGNED) ==="
