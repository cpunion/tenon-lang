#!/usr/bin/env bash
# Uploads built Linux .deb and .rpm packages to Gemfury (fury.io).
# Required env:
#   FURY_TOKEN   - Gemfury push token (configured as GitHub Actions secret)
#   FURY_ACCOUNT - Gemfury account/namespace (defaults to "tenon-lang")
set -euo pipefail

DIST_DIR="${1:-dist}"
ACCOUNT="${FURY_ACCOUNT:-tenon-lang}"

if [ -z "${FURY_TOKEN:-}" ]; then
  echo "error: FURY_TOKEN is not set" >&2
  exit 1
fi

shopt -s nullglob
PKGS=("${DIST_DIR}"/*.deb "${DIST_DIR}"/*.rpm)
if [ "${#PKGS[@]}" -eq 0 ]; then
  echo "No .deb or .rpm packages found in ${DIST_DIR}"
  exit 0
fi

for pkg in "${PKGS[@]}"; do
  echo "Uploading $(basename "${pkg}") to Gemfury (${ACCOUNT})..."
  curl -fsSL -F "package=@${pkg}" "https://${FURY_TOKEN}@push.fury.io/${ACCOUNT}/"
  echo ""
done
echo "Gemfury upload complete."
