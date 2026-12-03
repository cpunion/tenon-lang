# WinGet Packaging Templates (`TautLang.Taut`)

Run `packaging/scripts/generate-winget.sh` (or download `taut-<tag>-winget-manifests.tar.gz` attached to every GitHub Release) to get SHA-256 populated WinGet 1.6 manifests ready for `microsoft/winget-pkgs`:

```
manifests/t/TautLang/Taut/<version>/
  TautLang.Taut.yaml
  TautLang.Taut.installer.yaml
  TautLang.Taut.locale.en-US.yaml
```

Validate and submit with `wingetcreate`:
```powershell
winget validate --manifest .\winget
wingetcreate submit --token $env:GITHUB_TOKEN .\winget
```
