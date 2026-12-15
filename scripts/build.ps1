param(
    [ValidateSet("none", "build", "patch", "minor", "major")]
    [string]$Bump = "build",
    [ValidateSet("gui", "cli", "all")]
    [string]$Target = "all",
    [switch]$Release,
    [switch]$Cuda
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root

try {
    $cargoPath = Join-Path $Root "Cargo.toml"
    $buildNumPath = Join-Path $Root "BUILD_NUMBER"

    $cargoText = Get-Content $cargoPath -Raw
    if ($cargoText -notmatch '(?m)^version\s*=\s*"(\d+)\.(\d+)\.(\d+)"') {
        throw "Tidak menemukan field version di Cargo.toml"
    }
    [int]$major = $Matches[1]
    [int]$minor = $Matches[2]
    [int]$patch = $Matches[3]

    [int]$buildNum = 1
    if (Test-Path $buildNumPath) {
        $rawNum = (Get-Content $buildNumPath -Raw).Trim()
        if ($rawNum -match '^\d+$') {
            $buildNum = [int]$rawNum
        }
    }

    switch ($Bump) {
        "build" { $buildNum += 1 }
        "patch" { $patch += 1; $buildNum = 1 }
        "minor" { $minor += 1; $patch = 0; $buildNum = 1 }
        "major" { $major += 1; $minor = 0; $patch = 0; $buildNum = 1 }
        "none"  { }
    }

    $newSemver = "$major.$minor.$patch"
    if ($Bump -in @("patch", "minor", "major")) {
        $updatedCargo = [regex]::Replace(
            $cargoText,
            '(?m)^version\s*=\s*"\d+\.\d+\.\d+"',
            "version = `"$newSemver`"",
            1
        )
        [System.IO.File]::WriteAllText($cargoPath, $updatedCargo)
    }
    if ($Bump -ne "none") {
        [System.IO.File]::WriteAllText($buildNumPath, "$buildNum`n")
    }

    Write-Host "=== smartLLM Build: v$newSemver (build $buildNum) ===" -ForegroundColor Cyan

    # Auto-configure MSVC + Windows SDK if link.exe is not in PATH.
    if (-not (Get-Command link.exe -ErrorAction SilentlyContinue)) {
        $msvc = "C:\Program Files\Microsoft Visual Studio\18\Professional\VC\Tools\MSVC\14.51.36231"
        $sdk = "C:\Program Files (x86)\Windows Kits\10"
        if (Test-Path "$msvc\bin\Hostx64\x64\link.exe") {
            $env:PATH = "$msvc\bin\Hostx64\x64;$sdk\bin\10.0.26100.0\x64;$env:PATH"
            $env:LIB = "$msvc\lib\x64;$sdk\Lib\10.0.26100.0\um\x64;$sdk\Lib\10.0.26100.0\ucrt\x64"
            $env:INCLUDE = "$msvc\include;$sdk\Include\10.0.26100.0\ucrt;$sdk\Include\10.0.26100.0\um;$sdk\Include\10.0.26100.0\shared"
        }
    }

    $cargoArgs = @("build", "--offline")
    if ($Release) { $cargoArgs += "--release" }
    if ($Cuda) {
        if (-not $env:CUDA_PATH -or -not (Test-Path "$env:CUDA_PATH\bin\nvcc.exe")) {
            $cudaDir = Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Directory -ErrorAction SilentlyContinue |
                Sort-Object Name -Descending | Select-Object -First 1
            if ($cudaDir) {
                $env:CUDA_PATH = $cudaDir.FullName
                $env:PATH = "$($cudaDir.FullName)\bin;$env:PATH"
                Write-Host "CUDA Toolkit terdeteksi: $($cudaDir.FullName)" -ForegroundColor Yellow
            }
        }
        $cargoArgs += @("--no-default-features", "--features", "cuda,gui")
    }
    switch ($Target) {
        "gui" { $cargoArgs += @("--bin", "smartllm-gui") }
        "cli" { $cargoArgs += @("--bin", "smart_llm") }
        "all" { $cargoArgs += "--bins" }
    }

    Write-Host "Menjalankan: cargo $($cargoArgs -join ' ')" -ForegroundColor Gray
    & cargo @cargoArgs
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }

    Write-Host "Build selesai: smartLLM v$newSemver (build $buildNum)" -ForegroundColor Green
}
finally {
    Pop-Location
}
