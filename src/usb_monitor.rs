//! USB discovery and lifecycle tracking for the Coral USB Accelerator.
//!
//! The accelerator shows up under two different IDs:
//!
//! | VID:PID     | Vendor                 | Meaning                                       |
//! |-------------|------------------------|-----------------------------------------------|
//! | `1a6e:089a` | Global Unichip Corp.   | Bootloader / DFU: firmware not loaded yet     |
//! | `18d1:9302` | Google Inc.            | Runtime: firmware loaded by libedgetpu        |
//!
//! When libedgetpu opens a device in DFU mode it uploads the firmware; the
//! device then drops off the bus and re-enumerates as `18d1:9302`. We debounce
//! "missing" polls so that blip is not reported as an unplug.
//!
//! libusb has no hotplug support on Windows, so this module polls (default
//! every 750 ms) on a dedicated OS thread and publishes snapshots through a
//! `tokio::sync::watch` channel.
//!
//! The monitor only *enumerates* devices (no open) except for a short driver
//! check, which is skipped while the TPU bridge holds the device open
//! (`claimed` flag) because WinUSB/UsbDk allow only one owner.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[cfg(windows)]
use rusb::UsbContext; // only the UsbDk probe needs it
use serde::Serialize;
use tokio::sync::watch;
use tracing::{debug, error, info, warn};

pub const DFU_VID_PID: (u16, u16) = (0x1a6e, 0x089a);
pub const RUNTIME_VID_PID: (u16, u16) = (0x18d1, 0x9302);

/// Where the accelerator is in its lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UsbPhase {
    Disconnected,
    /// `1a6e:089a` - present, firmware not loaded.
    Bootloader,
    /// `18d1:9302` - firmware loaded, ready for the Edge TPU runtime.
    Runtime,
}

/// Is a usable kernel driver bound to the device?
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "status", content = "detail", rename_all = "snake_case")]
pub enum DriverStatus {
    /// Not checked yet (or no device).
    Unknown,
    /// libusb could open the device; detail names the backend.
    Ok(String),
    /// The device is held open by the TPU runtime (or another process).
    InUse(String),
    /// No WinUSB / UsbDk driver: libusb reports NOT_SUPPORTED.
    Missing(String),
    /// Some other USB error.
    Error(String),
}

impl DriverStatus {
    pub fn is_missing(&self) -> bool {
        matches!(self, Self::Missing(_))
    }
    pub fn label(&self) -> String {
        match self {
            Self::Unknown => "unknown".into(),
            Self::Ok(d) => format!("OK ({d})"),
            Self::InUse(d) => format!("OK - {d}"),
            Self::Missing(d) => format!("MISSING - {d}"),
            Self::Error(d) => format!("error - {d}"),
        }
    }
}

/// Negotiated USB link speed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkSpeed {
    Unknown,
    Low,
    Full,
    High,
    Super,
    SuperPlus,
}

impl LinkSpeed {
    fn from_rusb(s: rusb::Speed) -> Self {
        match s {
            rusb::Speed::Low => Self::Low,
            rusb::Speed::Full => Self::Full,
            rusb::Speed::High => Self::High,
            rusb::Speed::Super => Self::Super,
            rusb::Speed::SuperPlus => Self::SuperPlus,
            _ => Self::Unknown,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::Low => "USB 1.0 Low-Speed (1.5 Mbps)",
            Self::Full => "USB 1.1 Full-Speed (12 Mbps)",
            Self::High => "USB 2.0 High-Speed (480 Mbps)",
            Self::Super => "USB 3.0 SuperSpeed (5 Gbps)",
            Self::SuperPlus => "USB 3.1 SuperSpeed+ (10 Gbps)",
        }
    }

    /// True if the link is slower than USB 3 (port or cable bottleneck).
    pub fn is_bottleneck(self) -> bool {
        matches!(self, Self::Low | Self::Full | Self::High)
    }
}

/// Published state of the USB side.
#[derive(Debug, Clone, Serialize)]
pub struct UsbSnapshot {
    pub phase: UsbPhase,
    /// e.g. "18d1:9302", or None when disconnected.
    pub vid_pid: Option<String>,
    pub bus: Option<u8>,
    pub address: Option<u8>,
    pub link_speed: LinkSpeed,
    pub driver: DriverStatus,
    /// Enumeration-level error (libusb failed entirely).
    pub error: Option<String>,
    /// Incremented every time a *new* physical session starts (plug-in or
    /// power cycle). The bridge uses this to know its handles are stale.
    pub generation: u64,
    /// True while a "missing" streak is being debounced.
    pub re_enumerating: bool,
}

impl Default for UsbSnapshot {
    fn default() -> Self {
        Self {
            phase: UsbPhase::Disconnected,
            vid_pid: None,
            bus: None,
            address: None,
            link_speed: LinkSpeed::Unknown,
            driver: DriverStatus::Unknown,
            error: None,
            generation: 0,
            re_enumerating: false,
        }
    }
}

impl UsbSnapshot {
    pub fn vid_pid_label(&self) -> String {
        self.vid_pid.clone().unwrap_or_else(|| "Not detected".into())
    }
    pub fn link_speed_label(&self) -> &'static str {
        if self.phase == UsbPhase::Disconnected {
            "n/a"
        } else {
            self.link_speed.label()
        }
    }
}

/// What a single bus scan found.
struct Found {
    phase: UsbPhase,
    vid: u16,
    pid: u16,
    bus: u8,
    address: u8,
    speed: LinkSpeed,
    device: rusb::Device<rusb::GlobalContext>,
}

/// How the device was found this poll.
enum Seen {
    /// libusb can see it (a driver is bound, or UsbDk).
    Usb(Found),
    /// Only Windows PnP sees it (typically: no driver installed).
    Pnp(crate::pnp::PnpDevice),
}

/// Scan the bus for a Coral accelerator (first match wins; runtime preferred).
fn scan() -> rusb::Result<Option<Found>> {
    let mut best: Option<Found> = None;
    for device in rusb::devices()?.iter() {
        let Ok(desc) = device.device_descriptor() else {
            continue;
        };
        let ids = (desc.vendor_id(), desc.product_id());
        let phase = if ids == RUNTIME_VID_PID {
            UsbPhase::Runtime
        } else if ids == DFU_VID_PID {
            UsbPhase::Bootloader
        } else {
            continue;
        };
        let found = Found {
            phase,
            vid: ids.0,
            pid: ids.1,
            bus: device.bus_number(),
            address: device.address(),
            speed: LinkSpeed::from_rusb(device.speed()),
            device,
        };
        if best.is_none() || phase == UsbPhase::Runtime {
            best = Some(found);
        }
    }
    Ok(best)
}

/// Try to open the device to find out whether a usable driver is bound.
///
/// * WinUSB (installed by the Coral driver package / Zadig): the default
///   libusb backend opens it.
/// * UsbDk (installed by the Edge TPU runtime): libusb needs the UsbDk
///   backend option; UsbDk can claim the device even with no function driver.
/// * Neither: libusb returns `NOT_SUPPORTED` -> driver missing.
fn check_driver(found: &Found) -> DriverStatus {
    match found.device.open() {
        Ok(_handle) => return DriverStatus::Ok("WinUSB".into()), // handle closes on drop
        Err(rusb::Error::Busy) | Err(rusb::Error::Access) => {
            return DriverStatus::InUse("held by another process".into())
        }
        Err(rusb::Error::NotSupported) | Err(rusb::Error::NotFound) => { /* try UsbDk below */ }
        Err(e) => return DriverStatus::Error(e.to_string()),
    }

    #[cfg(windows)]
    {
        match rusb::Context::with_options(&[rusb::UsbOption::use_usbdk()]) {
            Ok(ctx) => {
                if let Ok(list) = ctx.devices() {
                    for d in list.iter() {
                        let same = d.bus_number() == found.bus && d.address() == found.address;
                        if !same {
                            continue;
                        }
                        return match d.open() {
                            Ok(_h) => DriverStatus::Ok("UsbDk".into()),
                            Err(rusb::Error::Busy) | Err(rusb::Error::Access) => {
                                DriverStatus::InUse("held by another process".into())
                            }
                            Err(e) => DriverStatus::Missing(format!(
                                "UsbDk is installed but cannot open the device ({e})"
                            )),
                        };
                    }
                }
            }
            Err(e) => debug!("UsbDk backend unavailable: {e}"),
        }
    }

    DriverStatus::Missing(
        "no WinUSB/UsbDk driver bound to the device - install the Edge TPU driver".into(),
    )
}

/// Spawn the polling thread. Returns the receiving side of the snapshot channel.
pub fn spawn(
    poll_interval: Duration,
    debounce_polls: u32,
    claimed: Arc<AtomicBool>,
    tx: watch::Sender<UsbSnapshot>,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    std::thread::Builder::new()
        .name("usb-monitor".into())
        .spawn(move || run(poll_interval, debounce_polls, claimed, tx))
}

fn run(
    poll_interval: Duration,
    debounce_polls: u32,
    claimed: Arc<AtomicBool>,
    tx: watch::Sender<UsbSnapshot>,
) {
    info!("USB monitor started (poll every {} ms)", poll_interval.as_millis());
    let mut cur = UsbSnapshot::default();
    let mut misses: u32 = 0;
    let mut last_enum_error: Option<String> = None;
    let mut last_driver_check = Instant::now() - Duration::from_secs(60);

    loop {
        if tx.is_closed() {
            info!("USB monitor stopping (no receivers)");
            return;
        }

        let mut next = cur.clone();
        // Windows' own device list sees the Coral even with no driver bound
        // (Device Manager code 28), when libusb cannot.
        let pnp = crate::pnp::find_coral();
        let pnp_best = pnp
            .iter()
            .find(|d| (d.vid, d.pid) == RUNTIME_VID_PID)
            .or_else(|| pnp.first())
            .cloned();
        let seen = match scan() {
            Ok(Some(f)) => Ok(Some(Seen::Usb(f))),
            Ok(None) => Ok(pnp_best.clone().map(Seen::Pnp)),
            Err(e) => match pnp_best.clone() {
                Some(d) => Ok(Some(Seen::Pnp(d))),
                None => Err(e),
            },
        };
        match seen {
            Ok(Some(seen)) => {
                misses = 0;
                next.error = None;
                next.re_enumerating = false;
                last_enum_error = None;

                let (phase, vid, pid, bus, address, speed) = match &seen {
                    Seen::Usb(f) => (f.phase, f.vid, f.pid, Some(f.bus), Some(f.address), f.speed),
                    Seen::Pnp(d) => {
                        let phase = if (d.vid, d.pid) == RUNTIME_VID_PID {
                            UsbPhase::Runtime
                        } else {
                            UsbPhase::Bootloader
                        };
                        (phase, d.vid, d.pid, None, None, LinkSpeed::Unknown)
                    }
                };

                let was = cur.phase;
                // A new physical session: plugged in from nothing, or the
                // device fell back to the bootloader (power was lost, so the
                // firmware - and any open handle - is gone).
                let new_session = was == UsbPhase::Disconnected
                    || (was == UsbPhase::Runtime && phase == UsbPhase::Bootloader);
                if new_session {
                    next.generation = cur.generation + 1;
                    next.driver = DriverStatus::Unknown;
                }
                if was != phase || new_session {
                    match phase {
                        UsbPhase::Bootloader => info!(
                            "Coral detected in bootloader/DFU mode ({vid:04x}:{pid:04x}) - firmware not loaded yet"
                        ),
                        UsbPhase::Runtime => info!("Coral detected in runtime mode ({vid:04x}:{pid:04x})"),
                        UsbPhase::Disconnected => {}
                    }
                    if speed.is_bottleneck() {
                        warn!(
                            "Coral negotiated {} - use a USB 3 port and cable for full throughput",
                            speed.label()
                        );
                    }
                }
                next.phase = phase;
                next.vid_pid = Some(format!("{vid:04x}:{pid:04x}"));
                next.bus = bus;
                next.address = address;
                next.link_speed = speed;

                // Driver check: never while the runtime owns the device.
                let d = if claimed.load(Ordering::Acquire) {
                    DriverStatus::InUse("open in Edge TPU runtime".into())
                } else {
                    // Windows' problem code is the most direct answer.
                    let pnp_problem = pnp
                        .iter()
                        .find(|d| (d.vid, d.pid) == (vid, pid))
                        .and_then(|d| d.problem);
                    match (&seen, pnp_problem) {
                        (_, Some(code)) => DriverStatus::Missing(crate::pnp::problem_text(code)),
                        (Seen::Pnp(_), None) => DriverStatus::Error(
                            "Windows lists the device but libusb cannot open it - re-plug it or re-run the driver install"
                                .into(),
                        ),
                        (Seen::Usb(f), None) => {
                            let phase_changed = was != phase;
                            let stale =
                                matches!(next.driver, DriverStatus::Unknown | DriverStatus::InUse(_)) || phase_changed;
                            // While missing, re-check every ~2 s so we notice a fresh install.
                            let recheck = matches!(next.driver, DriverStatus::Missing(_) | DriverStatus::Error(_))
                                && last_driver_check.elapsed() > Duration::from_secs(2);
                            if stale || recheck {
                                last_driver_check = Instant::now();
                                check_driver(f)
                            } else {
                                next.driver.clone()
                            }
                        }
                    }
                };
                if d != cur.driver {
                    match &d {
                        DriverStatus::Missing(m) => error!("USB driver missing: {m}"),
                        DriverStatus::Error(m) => error!("USB driver problem: {m}"),
                        DriverStatus::Ok(b) => info!("USB driver OK ({b})"),
                        _ => {}
                    }
                }
                next.driver = d;
            }
            Ok(None) => {
                if cur.phase != UsbPhase::Disconnected {
                    misses += 1;
                    if misses >= debounce_polls {
                        warn!("Coral disconnected - waiting for it to be plugged back in");
                        next = UsbSnapshot {
                            generation: cur.generation,
                            ..UsbSnapshot::default()
                        };
                    } else {
                        debug!("Coral missing ({misses}/{debounce_polls}) - may be re-enumerating");
                        next.re_enumerating = true;
                    }
                }
            }
            Err(e) => {
                let msg = format!("USB enumeration failed: {e}");
                if last_enum_error.as_deref() != Some(msg.as_str()) {
                    error!("{msg}");
                    last_enum_error = Some(msg.clone());
                }
                next.error = Some(msg);
            }
        }

        if !same_state(&cur, &next) {
            cur = next;
            tx.send_replace(cur.clone());
        }
        std::thread::sleep(poll_interval);
    }
}

fn same_state(a: &UsbSnapshot, b: &UsbSnapshot) -> bool {
    a.phase == b.phase
        && a.vid_pid == b.vid_pid
        && a.bus == b.bus
        && a.address == b.address
        && a.link_speed == b.link_speed
        && a.driver == b.driver
        && a.error == b.error
        && a.generation == b.generation
        && a.re_enumerating == b.re_enumerating
}
