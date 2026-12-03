# Gemfury (`fury.io`) APT & RPM Repository Setup for Taut

`.github/workflows/release.yml` builds native `.deb` (amd64, arm64) and `.rpm` (x86_64, aarch64) packages on every release tag (`v*`) using `packaging/fury/build_linux_pkgs.sh`.

## Enabling Automatic Gemfury Publishing

1. Create a Gemfury account (recommended namespace: `taut-lang`) at <https://gemfury.com/>.
2. Copy your **Push Token** from Gemfury settings and store it in GitHub repository secrets as `FURY_TOKEN`.
3. Optionally set GitHub repository variable `FURY_ACCOUNT` (defaults to `taut-lang`).
4. Every subsequent `v*` release automatically pushes all `.deb` and `.rpm` packages to Gemfury.

## User Install Commands (once published to `taut-lang` on Gemfury)

### Debian / Ubuntu (APT)
```bash
echo "deb [trusted=yes] https://apt.fury.io/taut-lang/ /" | sudo tee /etc/apt/sources.list.d/taut.list
sudo apt-get update
sudo apt-get install -y taut z3
```

### Fedora / RHEL / Rocky (DNF / YUM)
```bash
cat <<'EOF' | sudo tee /etc/yum.repos.d/taut.repo
[taut]
name=Taut Repository
baseurl=https://yum.fury.io/taut-lang/
enabled=1
gpgcheck=0
EOF
sudo dnf install -y taut
```
