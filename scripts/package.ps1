<#
  Build TPU_Launcher.exe (release) and assemble a portable, zippable folder:

    dist\TPU_Launcher\
      TPU_Launcher.exe   config.toml   test_client.py   README.md
      libs\tensorflowlite_c.dll  libs\libusb-1.0.dll
      libs\standard\edgetpu.dll  libs\max\edgetpu.dll
      libs\msvcp140.dll  libs\vcruntime140.dll  libs\vcruntime140_1.dll
      drivers\install_driver.ps1  drivers\edgetpu_runtime\...
    dist\TPU_Launcher_portable.zip

  Easiest: run  package.cmd  in the project root. All parameters are optional:
    -EdgeTpuRuntime  edgetpu_runtime_*.zip or folder (default: download it)
    -TfLiteDll       tensorflowlite_c.dll (default: <project>\libs\tensorflowlite_c.dll)
#>
param(
    [string] $EdgeTpuRuntime = '',
    [string] $TfLiteDll = '',
    [string] $VcRedistDir = '',
    [switch] $SkipBuild
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root

# Ensure .cargo\config.toml (x64 MSVC target + static CRT) is in place.
$cargoCfg = Join-Path $root '.cargo\config.toml'
if (-not (Test-Path $cargoCfg)) {
    New-Item -ItemType Directory -Force -Path (Split-Path $cargoCfg) | Out-Null
    Copy-Item (Join-Path $root 'scripts\cargo-config.toml') $cargoCfg
    Write-Host 'Installed .cargo\config.toml from scripts\cargo-config.toml'
}

if (-not $SkipBuild) {
    Write-Host '== cargo build --release' -ForegroundColor Cyan
    cargo build --release
    if ($LASTEXITCODE -ne 0) { throw 'cargo build failed' }
}
$exe = Join-Path $root 'target\x86_64-pc-windows-msvc\release\TPU_Launcher.exe'
if (-not (Test-Path $exe)) { throw "not found: $exe" }

if (-not $TfLiteDll) { $TfLiteDll = Join-Path $root 'libs\tensorflowlite_c.dll' }
if (-not (Test-Path $TfLiteDll)) {
    throw "tensorflowlite_c.dll not found at $TfLiteDll - run build_tflite_c.cmd first (or pass -TfLiteDll)"
}

$dist = Join-Path $root 'dist\TPU_Launcher'
if (Test-Path $dist) { Remove-Item $dist -Recurse -Force }
New-Item -ItemType Directory -Force -Path "$dist\libs", "$dist\drivers", "$dist\logs" | Out-Null
Copy-Item $exe, 'config.toml', 'test_client.py', 'README.md' $dist
Copy-Item $TfLiteDll "$dist\libs\tensorflowlite_c.dll"

# edgetpu.dll (standard + max), libusb, driver payload, VC++ runtime.
& (Join-Path $PSScriptRoot 'setup_runtime.ps1') -Runtime $EdgeTpuRuntime -Dest $dist -VcRedistDir $VcRedistDir

$zip = Join-Path $root 'dist\TPU_Launcher_portable.zip'
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path $dist -DestinationPath $zip
# The exe alone is also distributable: it embeds tensorflowlite_c.dll + the
# VC++ runtime and downloads Google's runtime via its "Run setup" button.
Copy-Item $exe (Join-Path $root 'dist\TPU_Launcher.exe') -Force
Write-Host "== Self-installing exe: $(Join-Path $root 'dist\TPU_Launcher.exe')" -ForegroundColor Green
Write-Host "== Portable folder: $dist" -ForegroundColor Green
Write-Host "== Zip:             $zip" -ForegroundColor Green
