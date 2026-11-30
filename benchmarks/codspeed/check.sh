#!/bin/sh
set -eu

repo=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
compiler="$repo/target/release/tenon"
source_file="$repo/examples/stdlib_test.tn"
unset TENON_NO_CACHE TENON_NO_DISK_CACHE

case "${1:-}" in
    cold)
        workdir=$(mktemp -d)
        trap 'rm -rf -- "$workdir"' EXIT
        cd "$workdir"
        "$compiler" check "$source_file"
        ;;
    warm)
        workdir="$repo/target/codspeed/warm"
        mkdir -p "$workdir"
        cd "$workdir"
        exec "$compiler" check "$source_file"
        ;;
    *)
        echo "usage: $0 cold|warm" >&2
        exit 2
        ;;
esac
