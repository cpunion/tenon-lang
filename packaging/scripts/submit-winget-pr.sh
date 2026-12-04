#!/usr/bin/env bash
# Submits a TautLang.Taut manifest PR directly to microsoft/winget-pkgs via the
# GitHub Git Data API (no multi-GB winget-pkgs clone required).
#
# Usage:
#   submit-winget-pr.sh <tag> <manifests_dir> [fork_repo] [source_repo]
#
# Requires:
#   - `gh` authenticated (or GH_TOKEN set with public_repo/repo scope on fork + upstream)
#   - `jq` and `base64`
set -euo pipefail

TAG="$1"
MANIFEST_DIR="$2"
FORK_REPO="${3:-cpunion/winget-pkgs}"
SOURCE_REPO="${4:-taut-lang/taut}"
UPSTREAM_REPO="microsoft/winget-pkgs"
VER="${TAG#v}"
FORK_OWNER="${FORK_REPO%%/*}"
BRANCH="taut-lang-taut-${VER}"
PREFIX="manifests/t/TautLang/Taut/${VER}"

for f in TautLang.Taut.yaml TautLang.Taut.installer.yaml TautLang.Taut.locale.en-US.yaml; do
  if [ ! -f "${MANIFEST_DIR}/${f}" ]; then
    echo "ERROR: missing manifest file ${MANIFEST_DIR}/${f}" >&2
    exit 1
  fi
done

echo "Syncing ${FORK_REPO} master with ${UPSTREAM_REPO}..."
gh api -X POST "repos/${FORK_REPO}/merge-upstream" -f branch=master >/dev/null || true

BASE_COMMIT="$(gh api "repos/${FORK_REPO}/git/ref/heads/master" --jq '.object.sha')"
BASE_TREE="$(gh api "repos/${FORK_REPO}/git/commits/${BASE_COMMIT}" --jq '.tree.sha')"

create_blob() {
  local file="$1"
  local b64
  b64="$(base64 < "${file}" | tr -d '\n')"
  gh api -X POST "repos/${FORK_REPO}/git/blobs" \
    -f content="${b64}" \
    -f encoding="base64" \
    --jq '.sha'
}

BLOB_VER="$(create_blob "${MANIFEST_DIR}/TautLang.Taut.yaml")"
BLOB_INS="$(create_blob "${MANIFEST_DIR}/TautLang.Taut.installer.yaml")"
BLOB_LOC="$(create_blob "${MANIFEST_DIR}/TautLang.Taut.locale.en-US.yaml")"

TREE_PAYLOAD="$(jq -n \
  --arg base "${BASE_TREE}" \
  --arg p1 "${PREFIX}/TautLang.Taut.yaml" --arg s1 "${BLOB_VER}" \
  --arg p2 "${PREFIX}/TautLang.Taut.installer.yaml" --arg s2 "${BLOB_INS}" \
  --arg p3 "${PREFIX}/TautLang.Taut.locale.en-US.yaml" --arg s3 "${BLOB_LOC}" \
  '{
    base_tree: $base,
    tree: [
      { path: $p1, mode: "100644", type: "blob", sha: $s1 },
      { path: $p2, mode: "100644", type: "blob", sha: $s2 },
      { path: $p3, mode: "100644", type: "blob", sha: $s3 }
    ]
  }')"

NEW_TREE="$(printf '%s' "${TREE_PAYLOAD}" | gh api -X POST "repos/${FORK_REPO}/git/trees" --input - --jq '.sha')"

if gh api "repos/${UPSTREAM_REPO}/contents/manifests/t/TautLang/Taut" >/dev/null 2>&1; then
  TITLE="New version: TautLang.Taut version ${VER}"
  HEADING="New Version: \`TautLang.Taut\` ${TAG}"
else
  TITLE="New package: TautLang.Taut version ${VER}"
  HEADING="New Package: \`TautLang.Taut\` ${TAG}"
fi

COMMIT_PAYLOAD="$(jq -n \
  --arg msg "${TITLE}" \
  --arg tree "${NEW_TREE}" \
  --arg parent "${BASE_COMMIT}" \
  '{ message: $msg, tree: $tree, parents: [$parent] }')"

NEW_COMMIT="$(printf '%s' "${COMMIT_PAYLOAD}" | gh api -X POST "repos/${FORK_REPO}/git/commits" --input - --jq '.sha')"

if gh api "repos/${FORK_REPO}/git/ref/heads/${BRANCH}" >/dev/null 2>&1; then
  gh api -X PATCH "repos/${FORK_REPO}/git/refs/heads/${BRANCH}" \
    -f sha="${NEW_COMMIT}" \
    -F force=true >/dev/null
else
  gh api -X POST "repos/${FORK_REPO}/git/refs" \
    -f ref="refs/heads/${BRANCH}" \
    -f sha="${NEW_COMMIT}" >/dev/null
fi

EXISTING_PR="$(gh pr list --repo "${UPSTREAM_REPO}" --head "${FORK_OWNER}:${BRANCH}" --state open --json url --jq '.[0].url // empty')"
if [ -n "${EXISTING_PR}" ]; then
  echo "Updated existing WinGet PR: ${EXISTING_PR}"
  exit 0
fi

BODY="$(cat <<EOF
### ${HEADING}

- **Homepage**: https://taut-lang.github.io/
- **Repository**: https://github.com/${SOURCE_REPO}
- **License**: MIT
- **Architectures**: \`x64\`, \`arm64\`, \`x86\` (portable zip containing \`bin\\taut.exe\`, \`bin\\taut-llm.exe\`, \`bin\\taut-dist.exe\`, and \`share\\taut\\std\`)
- **Checksums**: Verified against official \`SHA256SUMS.txt\` on https://github.com/${SOURCE_REPO}/releases/tag/${TAG}
EOF
)"

gh pr create \
  --repo "${UPSTREAM_REPO}" \
  --base master \
  --head "${FORK_OWNER}:${BRANCH}" \
  --title "${TITLE}" \
  --body "${BODY}"
