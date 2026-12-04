# Taut SHA-256 verified installer for Windows (x64, ARM64, and 32-bit x86 MSVC).
# Usage:
#   irm https://raw.githubusercontent.com/taut-lang/taut/main/packaging/install.ps1 | iex
# Optional env vars:
#   $env:TAUT_VERSION = "v0.2.0"
#   $env:TAUT_REPO = "taut-lang/taut"
#   $env:TAUT_INSTALL_DIR = "$HOME\.taut"
#   $env:TAUT_TARGET = "x86_64-pc-windows-msvc" # or aarch64-pc-windows-msvc / i686-pc-windows-msvc

$ErrorActionPreference = "Stop"

$Repo = if ($env:TAUT_REPO) { $env:TAUT_REPO } else { "taut-lang/taut" }
$InstallDir = if ($env:TAUT_INSTALL_DIR) { $env:TAUT_INSTALL_DIR } else { Join-Path $HOME ".taut" }
$Version = $env:TAUT_VERSION
if ($env:TAUT_TARGET) {
    $Target = $env:TAUT_TARGET
} else {
    $Arch = try { [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString().ToLowerInvariant() } catch { $env:PROCESSOR_ARCHITECTURE.ToLowerInvariant() }
    switch ($Arch) {
        "arm64" { $Target = "aarch64-pc-windows-msvc" }
        "x86"   { $Target = "i686-pc-windows-msvc" }
        default { $Target = "x86_64-pc-windows-msvc" }
    }
}

if (-not $Version) {
    Write-Host "Resolving latest Taut release from $Repo..."
    $Releases = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases?per_page=1"
    if (-not $Releases -or $Releases.Count -lt 1) {
        throw "Could not resolve release tag from $Repo; set `$env:TAUT_VERSION."
    }
    $Version = $Releases[0].tag_name
}

$Archive = "taut-$Version-$Target.zip"
$BaseUrl = "https://github.com/$Repo/releases/download/$Version"
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("taut-install-" + [System.Guid]::NewGuid().ToString("N"))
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

    & (Join-Path $BinDir "taut.exe") --version
    Write-Host "Installed Taut to $InstallDir. Restart your shell if needed."
}
finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $TmpDir
}
