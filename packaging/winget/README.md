# WinGet Packaging Templates (`TautLang.Taut`)

WinGet 1.6 manifests are generated during `.github/workflows/release.yml` and submitted directly as a PR to `microsoft/winget-pkgs` (they are not attached to GitHub Release pages):

```
manifests/t/TautLang/Taut/<version>/
  TautLang.Taut.yaml
  TautLang.Taut.installer.yaml
  TautLang.Taut.locale.en-US.yaml
```

To generate and submit manually from any tagged release:
```bash
gh release download v0.2.0 --repo taut-lang/taut -p SHA256SUMS.txt -O /tmp/SHA256SUMS.txt
packaging/scripts/generate-winget.sh v0.2.0 /tmp/SHA256SUMS.txt taut-lang/taut /tmp/winget
packaging/scripts/submit-winget-pr.sh v0.2.0 /tmp/winget cpunion/winget-pkgs taut-lang/taut
```

Or validate locally on Windows with `winget`:
```powershell
winget validate --manifest .\winget
```
