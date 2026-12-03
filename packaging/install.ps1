# Tenon SHA-256 verified installer for Windows (x86_64 MSVC).
# Usage:
#   irm https://raw.githubusercontent.com/cpunion/tenon-lang/main/packaging/install.ps1 | iex
# Optional env vars:
#   $env:TENON_VERSION = "v0.1.0-alpha.1"
#   $env:TENON_REPO = "cpunion/tenon-lang"
#   $env:TENON_INSTALL_DIR = "$HOME\.tenon"

$ErrorActionPreference = "Stop"

$Repo = if ($env:TENON_REPO) { $env:TENON_REPO } else { "cpunion/tenon-lang" }
$InstallDir = if ($env:TENON_INSTALL_DIR) { $env:TENON_INSTALL_DIR } else { Join-Path $HOME ".tenon" }
$Version = $env:TENON_VERSION
$Target = "x86_64-pc-windows-msvc"

if (-not $Version) {
    Write-Host "Resolving latest Tenon release from $Repo..."
    $Releases = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases?per_page=1"
    if (-not $Releases -or $Releases.Count -lt 1) {
        throw "Could not resolve release tag from $Repo; set `$env:TENON_VERSION."
    }
    $Version = $Releases[0].tag_name
}

$Archive = "tenon-$Version-$Target.zip"
$BaseUrl = "https://github.com/$Repo/releases/download/$Version"
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("tenon-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    $ArchivePath = Join-Path $TmpDir $Archive
    $SumsPath = Join-Path $TmpDir "SHA256SUMS.txt"

    Write-Host "Downloading $Archive ($Repo $Version)..."
    Invoke-WebRequest -Uri "$BaseUrl/$Archive" -OutFile $ArchivePath
    Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsPath

    $Expected = $null
    foreach ($line in Get-Content $SumsPath) {
        if ($line -match "^([0-9a-fA-F]{64})\s+\*?$([regex]::Escape($Archive))$") {
            $Expected = $Matches[1].ToLowerInvariant()
            break
        }
    }
    if (-not $Expected) {
        throw "$Archive not found in SHA256SUMS.txt"
    }
    $Actual = (Get-FileHash -Path $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Expected -ne $Actual) {
        throw "SHA-256 mismatch for $Archive (expected $Expected, got $Actual)"
    }
    Write-Host "SHA-256 verified: $Actual"

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Expand-Archive -Path $ArchivePath -DestinationPath $InstallDir -Force

    $BinDir = Join-Path $InstallDir "bin"
    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not ($UserPath -split ";" | Where-Object { $_ -eq $BinDir })) {
        [Environment]::SetEnvironmentVariable("Path", "$BinDir;$UserPath", "User")
        $env:Path = "$BinDir;$env:Path"
        Write-Host "Added $BinDir to User PATH."
    }

    & (Join-Path $BinDir "tenon.exe") --version
    Write-Host "Installed Tenon to $InstallDir. Restart your shell if needed."
}
finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $TmpDir
}
