<#
  TPU Launcher - one-time Edge TPU USB driver installer.

  Started elevated (UAC) by TPU_Launcher.exe when it detects that no
  WinUSB/UsbDk driver is bound to the Coral USB Accelerator, or manually:
      powershell -ExecutionPolicy Bypass -File drivers\install_driver.ps1

  Installs, from Google's edgetpu_runtime package unpacked into
  drivers\edgetpu_runtime\ :
    1. UsbDk (third_party\usbdk\UsbDk_*_x64.msi)   - the USB backend libedgetpu uses
    2. the Coral accelerator driver .inf (third_party\coral_accelerator_windows\*.inf)

  Unlike Google's install.bat it does NOT copy edgetpu.dll / libusb-1.0.dll
  into System32 - TPU Launcher loads them from its own libs\ folder.
#>
$ErrorActionPreference = 'Stop'
$here    = Split-Path -Parent $MyInvocation.MyCommand.Path
$payload = Join-Path $here 'edgetpu_runtime'
$log     = Join-Path $here 'install_driver.log'
Start-Transcript -Path $log -Append | Out-Null

function Fail($msg) {
    Write-Host "ERROR: $msg" -ForegroundColor Red
    Stop-Transcript | Out-Null
    Read-Host 'Press Enter to close'
    exit 1
}

$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Fail 'This script must run as Administrator (TPU Launcher starts it through a UAC prompt).'
}
if (-not (Test-Path $payload)) {
    Fail "Driver payload not found: $payload`nUnpack edgetpu_runtime_*.zip there (see README.md)."
}

Write-Host '== TPU Launcher: installing Edge TPU USB driver ==' -ForegroundColor Cyan

# 1. UsbDk
$msi = Get-ChildItem -Path $payload -Recurse -Filter 'UsbDk*x64*.msi' | Select-Object -First 1
if ($msi) {
    Write-Host "Installing UsbDk: $($msi.Name)"
    $p = Start-Process msiexec.exe -ArgumentList @('/i', "`"$($msi.FullName)`"", '/quiet', '/qb!', '/norestart') -Wait -PassThru
    # 0 = OK, 1638 = a newer/same version already installed, 3010 = reboot required
    if ($p.ExitCode -notin 0, 1638, 3010) { Fail "UsbDk installer failed (exit code $($p.ExitCode))" }
    if ($p.ExitCode -eq 3010) { Write-Host 'UsbDk installed - a reboot is required before use.' -ForegroundColor Yellow }
} else {
    Write-Host 'UsbDk MSI not found in the payload - skipping.' -ForegroundColor Yellow
}

# 2. Coral USB Accelerator WinUSB driver packages:
#    Coral_USB_Accelerator_(DFU).inf -> 1A6E:089A (bootloader, before firmware upload)
#    Coral_USB_Accelerator.inf       -> 18D1:9302 (runtime, after firmware upload)
#    (coral.inf in the same folder is the PCIe/M.2 driver and is not needed.)
$infs = Get-ChildItem -Path $payload -Recurse -Filter 'Coral_USB_Accelerator*.inf'
if (-not $infs) { Fail "Coral_USB_Accelerator*.inf not found under $payload" }
foreach ($inf in $infs) {
    Write-Host "Adding driver package: $($inf.Name)"
    & pnputil.exe /add-driver "$($inf.FullName)" /install
    # 259 = already up to date / no matching device right now, 3010 = reboot required
    if ($LASTEXITCODE -notin 0, 259, 3010) { Fail "pnputil failed for $($inf.Name) (exit code $LASTEXITCODE)" }
}

# Ask Windows to re-evaluate devices so a Coral that is already plugged in
# (Device Manager code 28) picks up the new driver without re-plugging.
# /scan-devices exists on Windows 10 2004+; ignore it on older builds.
try { & pnputil.exe /scan-devices | Out-Null } catch { }  # Windows PowerShell: never let this abort the script

Write-Host ''
Write-Host 'Done. TPU Launcher picks the Coral up automatically. If it still shows red, unplug and re-plug it once.' -ForegroundColor Green
Stop-Transcript | Out-Null
Start-Sleep -Seconds 4
