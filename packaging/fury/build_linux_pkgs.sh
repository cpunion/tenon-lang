#!/usr/bin/env bash
# Builds .deb and .rpm Linux packages for Tenon without external Ruby/fpm dependencies.
# Usage:
#   build_linux_pkgs.sh <version> <deb_arch> <rpm_arch> <bin_dir> <out_dir>
set -euo pipefail

VERSION="$1"
DEB_ARCH="$2"
RPM_ARCH="$3"
BIN_DIR="$4"
OUT_DIR="$5"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "${OUT_DIR}"

# Convert semver pre-release (0.1.0-alpha.1) into dpkg/rpm-friendly version strings
DEB_VER="$(echo "${VERSION}" | sed 's/-/~/g')"
RPM_VER="$(echo "${VERSION}" | cut -d'-' -f1)"
if [[ "${VERSION}" == *-* ]]; then
  RPM_REL="0.$(echo "${VERSION}" | cut -d'-' -f2- | tr '-' '.')"
else
  RPM_REL="1"
fi

# 1. Build Debian package (.deb)
DEB_STAGE="$(mktemp -d)"
trap 'rm -rf "${DEB_STAGE}"' EXIT

mkdir -p "${DEB_STAGE}/DEBIAN" "${DEB_STAGE}/usr/bin" "${DEB_STAGE}/usr/share/tenon" "${DEB_STAGE}/usr/share/doc/tenon"
cp "${BIN_DIR}/tenon" "${BIN_DIR}/tenon-llm" "${BIN_DIR}/tenon-dist" "${DEB_STAGE}/usr/bin/"
chmod 0755 "${DEB_STAGE}/usr/bin/tenon" "${DEB_STAGE}/usr/bin/tenon-llm" "${DEB_STAGE}/usr/bin/tenon-dist"
cp -R "${ROOT_DIR}/std" "${DEB_STAGE}/usr/share/tenon/std"
cp "${ROOT_DIR}/LICENSE" "${DEB_STAGE}/usr/share/doc/tenon/copyright"

cat > "${DEB_STAGE}/DEBIAN/control" <<EOF
Package: tenon
Version: ${DEB_VER}
Section: devel
Priority: optional
Architecture: ${DEB_ARCH}
Maintainer: Tenon Maintainers <maintainers@tenon-lang.org>
Recommends: z3, clang, llvm
Homepage: https://cpunion.github.io/tenon-lang/
Description: Tenon systems, GPU, and AI programming language with formal verification
 Zero-GC systems language featuring refinement types, executable StateMachine
 model checking, erased ghost fields, Perceus RC, and single-source GPU kernels.
EOF

DEB_OUT="${OUT_DIR}/tenon_${VERSION}_${DEB_ARCH}.deb"
dpkg-deb --build --root-owner-group "${DEB_STAGE}" "${DEB_OUT}"
echo "Built ${DEB_OUT}"

# 2. Build RPM package (.rpm)
RPM_TOP="$(mktemp -d)"
mkdir -p "${RPM_TOP}/BUILD" "${RPM_TOP}/RPMS" "${RPM_TOP}/SOURCES" "${RPM_TOP}/SPECS" "${RPM_TOP}/SRPMS"

cat > "${RPM_TOP}/SPECS/tenon.spec" <<EOF
%global debug_package %{nil}
Name:           tenon
Version:        ${RPM_VER}
Release:        ${RPM_REL}
Summary:        Tenon systems, GPU, and AI programming language with formal verification
License:        MIT
URL:            https://cpunion.github.io/tenon-lang/
Recommends:     z3 clang llvm

%description
Zero-GC systems language featuring refinement types, executable StateMachine
model checking, erased ghost fields, Perceus RC, and single-source GPU kernels.

%install
mkdir -p %{buildroot}/usr/bin %{buildroot}/usr/share/tenon %{buildroot}/usr/share/doc/tenon
install -m 0755 "${ROOT_DIR}/${BIN_DIR}/tenon" %{buildroot}/usr/bin/tenon
install -m 0755 "${ROOT_DIR}/${BIN_DIR}/tenon-llm" %{buildroot}/usr/bin/tenon-llm
install -m 0755 "${ROOT_DIR}/${BIN_DIR}/tenon-dist" %{buildroot}/usr/bin/tenon-dist
cp -R "${ROOT_DIR}/std" %{buildroot}/usr/share/tenon/std
install -m 0644 "${ROOT_DIR}/LICENSE" %{buildroot}/usr/share/doc/tenon/LICENSE

%files
/usr/bin/tenon
/usr/bin/tenon-llm
/usr/bin/tenon-dist
/usr/share/tenon/std
/usr/share/doc/tenon/LICENSE
EOF

rpmbuild -bb --define "_topdir ${RPM_TOP}" --target "${RPM_ARCH}" "${RPM_TOP}/SPECS/tenon.spec"
RPM_BUILT="$(find "${RPM_TOP}/RPMS" -name '*.rpm' | head -n 1)"
RPM_OUT="${OUT_DIR}/tenon-${VERSION}-${RPM_ARCH}.rpm"
cp "${RPM_BUILT}" "${RPM_OUT}"
rm -rf "${RPM_TOP}"
echo "Built ${RPM_OUT}"
