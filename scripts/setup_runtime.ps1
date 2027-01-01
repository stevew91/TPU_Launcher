<#
  Install Google's Edge TPU runtime files into a TPU Launcher folder:

    <Dest>\libs\standard\edgetpu.dll     (throttled build = standard clock)
    <Dest>\libs\max\edgetpu.dll          (direct build    = max clock)
    <Dest>\libs\libusb-1.0.dll
    <Dest>\libs\msvcp140.dll, vcruntime140*.dll   (app-local VC++ runtime, if found)
    <Dest>\drivers\edgetpu_runtime\{usbdk,coral_accelerator_windows}\

  With no -Runtime it downloads edgetpu_runtime_20221024.zip from Google's
  libedgetpu GitHub release into <project>\downloads\ first.

  Easiest: double-click / run  setup_runtime.cmd  in the project root.
#>
param(
    [string] $Runtime = '',      # edgetpu_runtime_*.zip or unpacked folder; empty = download
    [string] $Dest = '',         # target folder; default = project root
    [string] $VcRedistDir = ''   # folder holding msvcp140.dll etc.; auto-detected if empty
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # makes Invoke-WebRequest much faster on PS 5.1
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
if (-not $Dest) { $Dest = $root }
$url = 'https://github.com/google-coral/libedgetpu/releases/download/release-grouper/edgetpu_runtime_20221024.zip'

if (-not $Runtime) {
    $dl = Join-Path $root 'downloads'
    New-Item -ItemType Directory -Force -Path $dl | Out-Null
    $Runtime = Join-Path $dl 'edgetpu_runtime_20221024.zip'
    if (-not (Test-Path $Runtime)) {
        Write-Host "Downloading $url"
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $url -OutFile $Runtime -UseBasicParsing
    } else {
        Write-Host "Using cached $Runtime"
    }
}
if (-not (Test-Path $Runtime)) { throw "Runtime package not found: $Runtime" }

# Unpack the zip if needed.
$rt = $Runtime
if ($rt -like '*.zip') {
    $rt = Join-Path $env:TEMP 'tpu_launcher_edgetpu_runtime'
    if (Test-Path $rt) { Remove-Item $rt -Recurse -Force }
    Expand-Archive -Path $Runtime -DestinationPath $rt
}

$libs = Join-Path $Dest 'libs'
New-Item -ItemType Directory -Force -Path "$libs\standard", "$libs\max", "$Dest\drivers\edgetpu_runtime" | Out-Null

# edgetpu.dll: "throttled" -> standard, "direct" -> max (x64 Windows builds only).
$dlls = Get-ChildItem $rt -Recurse -Filter 'edgetpu.dll' | Where-Object FullName -match 'x64_windows'
$std = $dlls | Where-Object FullName -match 'throttled' | Select-Object -First 1
$max = $dlls | Where-Object FullName -match 'direct'    | Select-Object -First 1
if (-not $std -and -not $max) { throw "edgetpu.dll (x64_windows) not found in $Runtime" }
if ($std) { Copy-Item $std.FullName "$libs\standard\edgetpu.dll" -Force; Write-Host "libs\standard\edgetpu.dll  <- $($std.FullName)" }
if ($max) { Copy-Item $max.FullName "$libs\max\edgetpu.dll" -Force;      Write-Host "libs\max\edgetpu.dll       <- $($max.FullName)" }

$libusb = Get-ChildItem $rt -Recurse -Filter 'libusb-1.0.dll' |
          Where-Object FullName -notmatch 'x86|Win32' | Select-Object -First 1
if (-not $libusb) { $libusb = Get-ChildItem $rt -Recurse -Filter 'libusb-1.0.dll' | Select-Object -First 1 }
if (-not $libusb) { throw "libusb-1.0.dll not found in $Runtime" }
Copy-Item $libusb.FullName "$libs\libusb-1.0.dll" -Force
Write-Host "libs\libusb-1.0.dll        <- $($libusb.FullName)"

# Driver payload for the one-click installer.
$third = Get-ChildItem $rt -Recurse -Directory -Filter 'third_party' | Select-Object -First 1
foreach ($sub in 'usbdk', 'coral_accelerator_windows') {
    $p = if ($third) { Join-Path $third.FullName $sub } else { '' }
    if ($p -and (Test-Path $p)) {
        Copy-Item $p "$Dest\drivers\edgetpu_runtime\" -Recurse -Force
        Write-Host "drivers\edgetpu_runtime\$sub\"
    } else {
        Write-Warning "third_party\$sub not found in the runtime package"
    }
}
if ($Dest -ne $root) { Copy-Item (Join-Path $root 'drivers\install_driver.ps1') "$Dest\drivers\" -Force }

# App-local VC++ runtime (edgetpu.dll / tensorflowlite_c.dll link it dynamically).
if (-not $VcRedistDir) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vs = & $vswhere -latest -products * -property installationPath
        if ($vs) {
            $crt = Get-ChildItem "$vs\VC\Redist\MSVC" -Recurse -Directory -Filter 'Microsoft.VC14*.CRT' -ErrorAction SilentlyContinue |
                   Where-Object { $_.FullName -match '\\x64\\' -and $_.FullName -notmatch 'onecore|debug' } |
                   Sort-Object FullName -Descending | Select-Object -First 1
            if ($crt) { $VcRedistDir = $crt.FullName }
        }
    }
}
if ($VcRedistDir) {
    foreach ($f in 'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll') {
        $p = Join-Path $VcRedistDir $f
        if (Test-Path $p) { Copy-Item $p "$libs\" -Force }
    }
    Write-Host "App-local VC++ runtime copied from $VcRedistDir"
} else {
    Write-Warning 'VC++ runtime DLLs not found (no Visual Studio redist folder). Pass -VcRedistDir, or the target PC needs the VC++ Redistributable.'
}

Write-Host ''
if (Test-Path "$libs\tensorflowlite_c.dll") {
    Write-Host 'Edge TPU runtime installed. tensorflowlite_c.dll is present - ready to run.' -ForegroundColor Green
} else {
    Write-Host 'Edge TPU runtime installed.' -ForegroundColor Green
    Write-Host "Still missing: $libs\tensorflowlite_c.dll  ->  run build_tflite_c.cmd" -ForegroundColor Yellow
}
