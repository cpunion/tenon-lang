# WinGet Packaging Templates (`TenonLang.Tenon`)

Run `packaging/scripts/generate-winget.sh` (or download `tenon-<tag>-winget-manifests.tar.gz` attached to every GitHub Release) to get SHA-256 populated WinGet 1.6 manifests ready for `microsoft/winget-pkgs`:

```
manifests/t/TenonLang/Tenon/<version>/
  TenonLang.Tenon.yaml
  TenonLang.Tenon.installer.yaml
  TenonLang.Tenon.locale.en-US.yaml
```

Validate and submit with `wingetcreate`:
```powershell
winget validate --manifest .\winget
wingetcreate submit --token $env:GITHUB_TOKEN .\winget
```
