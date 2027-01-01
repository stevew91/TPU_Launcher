//! Kernel driver installation helper.
//!
//! A portable app cannot load a kernel-mode USB driver without admin rights,
//! so when the USB monitor reports `DriverStatus::Missing` the GUI offers a
//! one-click install that runs `drivers\install_driver.ps1` elevated (UAC).
//! The script installs the driver package that ships with Google's
//! `edgetpu_runtime` for Windows (UsbDk + the Coral WinUSB .inf), which the
//! user unpacks into `drivers\edgetpu_runtime\` (see README.md).

use std::path::{Path, PathBuf};

use anyhow::{bail, Result};

pub fn script_path(drivers_dir: &Path) -> PathBuf {
    drivers_dir.join("install_driver.ps1")
}

/// True if the installer script and a driver payload are present.
pub fn payload_present(drivers_dir: &Path) -> bool {
    script_path(drivers_dir).exists() && drivers_dir.join("edgetpu_runtime").is_dir()
}

/// Launch the installer elevated. Returns once UAC has started the process
/// (the USB monitor notices the new driver by itself afterwards).
pub fn launch_elevated_install(drivers_dir: &Path) -> Result<()> {
    let script = script_path(drivers_dir);
    if !script.exists() {
        bail!("{} not found", script.display());
    }
    if !drivers_dir.join("edgetpu_runtime").is_dir() {
        bail!(
            "driver payload missing: unpack Google's edgetpu_runtime_*.zip into {}",
            drivers_dir.join("edgetpu_runtime").display()
        );
    }
    tracing::info!("Requesting UAC elevation to install the Edge TPU USB driver...");
    imp::run_as_admin(
        "powershell.exe",
        &format!(
            "-NoProfile -ExecutionPolicy Bypass -File \"{}\"",
            script.display()
        ),
        drivers_dir,
    )
}

#[cfg(windows)]
mod imp {
    use super::*;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::UI::Shell::ShellExecuteW;
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

    fn wide(s: impl AsRef<std::ffi::OsStr>) -> Vec<u16> {
        s.as_ref().encode_wide().chain(std::iter::once(0)).collect()
    }

    pub fn run_as_admin(exe: &str, args: &str, cwd: &Path) -> Result<()> {
        let verb = wide("runas");
        let file = wide(exe);
        let params = wide(args);
        let dir = wide(cwd.as_os_str());
        // SAFETY: all strings are NUL-terminated UTF-16 buffers that outlive the call.
        let h = unsafe {
            ShellExecuteW(
                std::ptr::null_mut(),
                verb.as_ptr(),
                file.as_ptr(),
                params.as_ptr(),
                dir.as_ptr(),
                SW_SHOWNORMAL,
            )
        };
        // ShellExecuteW returns a value > 32 on success.
        if (h as isize) <= 32 {
            bail!("ShellExecuteW failed or UAC was declined (code {})", h as isize);
        }
        Ok(())
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;
    pub fn run_as_admin(_exe: &str, _args: &str, _cwd: &Path) -> Result<()> {
        bail!("driver installation is only supported on Windows")
    }
}
