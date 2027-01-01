//! Windows Plug and Play view of the Coral accelerator (SetupAPI / cfgmgr32).
//!
//! libusb only lists USB devices that have a driver it can talk to. A Coral
//! plugged into a PC that has never had the Edge TPU driver shows up in
//! Device Manager with problem code 28 (CM_PROB_FAILED_INSTALL) and is
//! *invisible* to libusb. Asking Windows directly lets us report
//! "connected, driver missing" (red) instead of "not detected" (yellow), and
//! offer the driver install.

/// A Coral device node as Windows sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PnpDevice {
    pub vid: u16,
    pub pid: u16,
    /// Device Manager problem code, if the device has a problem.
    pub problem: Option<u32>,
}

/// Human-readable Device Manager problem codes we are likely to see.
pub fn problem_text(code: u32) -> String {
    let what = match code {
        1 => "device is not configured correctly",
        10 => "device cannot start",
        18 | 28 => "drivers for this device are not installed",
        22 => "device is disabled",
        31 => "device is not working properly (driver failed to load)",
        39 => "driver is corrupted or missing",
        43 => "device reported a problem (USB error)",
        52 => "driver signature could not be verified",
        _ => "device has a problem",
    };
    format!("Windows Device Manager code {code}: {what}")
}

/// Parse `VID_xxxx&PID_xxxx` out of a hardware ID such as
/// `USB\VID_1A6E&PID_089A&REV_0100`.
#[cfg_attr(not(windows), allow(dead_code))] // used by the Windows scan + tests
pub fn parse_vid_pid(hwid: &str) -> Option<(u16, u16)> {
    let up = hwid.to_ascii_uppercase();
    let vid = up.split("VID_").nth(1)?.get(..4)?;
    let pid = up.split("PID_").nth(1)?.get(..4)?;
    Some((u16::from_str_radix(vid, 16).ok()?, u16::from_str_radix(pid, 16).ok()?))
}

#[cfg(windows)]
pub fn find_coral() -> Vec<PnpDevice> {
    use crate::usb_monitor::{DFU_VID_PID, RUNTIME_VID_PID};
    use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
        CM_Get_DevNode_Status, SetupDiDestroyDeviceInfoList, SetupDiEnumDeviceInfo, SetupDiGetClassDevsW,
        SetupDiGetDeviceRegistryPropertyW, CR_SUCCESS, DIGCF_ALLCLASSES, DIGCF_PRESENT, DN_HAS_PROBLEM,
        SPDRP_HARDWAREID, SP_DEVINFO_DATA,
    };

    let mut out = Vec::new();
    let enumerator: Vec<u16> = "USB\0".encode_utf16().collect();
    // SAFETY: standard SetupAPI enumeration; the set is destroyed below and
    // every buffer is sized from what the API reports.
    unsafe {
        let set = SetupDiGetClassDevsW(
            std::ptr::null(),
            enumerator.as_ptr(),
            std::ptr::null_mut(),
            DIGCF_ALLCLASSES | DIGCF_PRESENT,
        );
        if set == -1 {
            return out; // INVALID_HANDLE_VALUE
        }
        let mut i = 0u32;
        loop {
            let mut info = SP_DEVINFO_DATA {
                cbSize: std::mem::size_of::<SP_DEVINFO_DATA>() as u32,
                ..Default::default()
            };
            if SetupDiEnumDeviceInfo(set, i, &mut info) == 0 {
                break; // ERROR_NO_MORE_ITEMS
            }
            i += 1;

            let mut buf = [0u16; 1024];
            let mut needed = 0u32;
            let ok = SetupDiGetDeviceRegistryPropertyW(
                set,
                &info,
                SPDRP_HARDWAREID,
                std::ptr::null_mut(),
                buf.as_mut_ptr().cast(),
                (buf.len() * 2) as u32,
                &mut needed,
            );
            if ok == 0 {
                continue;
            }
            // REG_MULTI_SZ: check every ID in the list.
            let ids = String::from_utf16_lossy(&buf);
            let Some(ids) = ids
                .split('\0')
                .filter(|s| !s.is_empty())
                .find_map(parse_vid_pid)
                .filter(|v| *v == DFU_VID_PID || *v == RUNTIME_VID_PID)
            else {
                continue;
            };

            let (mut status, mut problem) = (0u32, 0u32);
            let problem = if CM_Get_DevNode_Status(&mut status, &mut problem, info.DevInst, 0) == CR_SUCCESS
                && status & DN_HAS_PROBLEM != 0
            {
                Some(problem)
            } else {
                None
            };
            out.push(PnpDevice {
                vid: ids.0,
                pid: ids.1,
                problem,
            });
        }
        SetupDiDestroyDeviceInfoList(set);
    }
    out
}

#[cfg(not(windows))]
pub fn find_coral() -> Vec<PnpDevice> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hardware_ids() {
        assert_eq!(parse_vid_pid(r"USB\VID_1A6E&PID_089A&REV_0100"), Some((0x1a6e, 0x089a)));
        assert_eq!(parse_vid_pid(r"USB\VID_18d1&PID_9302"), Some((0x18d1, 0x9302)));
        assert_eq!(parse_vid_pid(r"USB\ROOT_HUB30"), None);
    }
}
