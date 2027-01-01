<#
  Build tensorflowlite_c.dll (TF Lite C API, x64) from TensorFlow v2.5.0 -
  the version the final libedgetpu release was built against, so the
  TfLiteDelegate ABI matches edgetpu.dll.

  Requirements: Git, CMake >= 3.16, Visual Studio 2019 or 2022 with the
  "Desktop development with C++" workload (run from a "Developer PowerShell
  for VS" / "x64 Native Tools Command Prompt" so cmake finds the compiler).
  The finished DLL is copied to <project>\libs\tensorflowlite_c.dll.

  Easiest: run  build_tflite_c.cmd  in the project root.
#>
param(
    [string] $WorkDir = "$env:USERPROFILE\tflite_c_build",
    [string] $TfTag = 'v2.5.0'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
# Visual Studio bundles CMake but doesn't put it on PATH - find it if needed.
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vs = & $vswhere -latest -products * -property installationPath
        $vsCmake = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
        if (Test-Path "$vsCmake\cmake.exe") { $env:PATH = "$vsCmake;$env:PATH"; Write-Host "Using Visual Studio's CMake: $vsCmake" }
    }
}
foreach ($tool in 'git', 'cmake') {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "$tool not found on PATH. Install it (or use the Developer PowerShell for VS) and retry."
    }
}
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
Set-Location $WorkDir
if (-not (Test-Path tensorflow)) {
    git clone --depth 1 --branch $TfTag https://github.com/tensorflow/tensorflow.git
}
# A build folder left over from an earlier failed configure (wrong policy
# value, XNNPACK half-downloaded) is wiped once; the TF source is kept.
$marker = 'build\.tpu_launcher_configured_v2'
if ((Test-Path build) -and -not (Test-Path $marker)) {
    Write-Host 'Removing stale build folder from a previous attempt...'
    Remove-Item build -Recurse -Force
}
New-Item -ItemType Directory -Force -Path build | Out-Null
Set-Location build
if (Test-Path CMakeCache.txt) { Remove-Item CMakeCache.txt -Force }

# CMake 4.x refuses projects declaring cmake_minimum_required(VERSION < 3.5),
# which TF 2.5's bundled dependencies do. The environment variable also
# reaches the nested CMake runs that FetchContent/ExternalProject start.
$env:CMAKE_POLICY_VERSION_MINIMUM = '3.5'

# Arguments go in an array of quoted strings: Windows PowerShell would
# otherwise split "-DNAME=3.5" at the dot.
$cmakeArgs = @(
    '..\tensorflow\tensorflow\lite\c',
    '-A', 'x64',
    '-DCMAKE_BUILD_TYPE=Release',
    '-DCMAKE_POLICY_VERSION_MINIMUM=3.5',
    # XNNPACK is TF Lite's CPU accelerator - not needed for the Edge TPU, and
    # its own downloads (psimd, cpuinfo, ...) don't build with CMake 4.
    '-DTFLITE_ENABLE_XNNPACK=OFF',
    '-Wno-dev'
)
& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { throw 'CMake configure failed (see the FIRST error above)' }
New-Item -ItemType File -Force -Path '.tpu_launcher_configured_v2' | Out-Null

cmake --build . --config Release --parallel
if ($LASTEXITCODE -ne 0) { throw 'CMake build failed (see output above)' }
$dll = Get-ChildItem -Recurse -Filter tensorflowlite_c.dll | Select-Object -First 1
if (-not $dll) { throw 'tensorflowlite_c.dll was not produced' }
New-Item -ItemType Directory -Force -Path "$root\libs" | Out-Null
Copy-Item $dll.FullName "$root\libs\tensorflowlite_c.dll" -Force
Write-Host "Built: $($dll.FullName)" -ForegroundColor Green
Write-Host "Copied to $root\libs\tensorflowlite_c.dll" -ForegroundColor Green
