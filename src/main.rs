//! TPU Launcher - portable plug-and-play bridge for the Google Coral USB
//! Accelerator (Edge TPU), with a compact status GUI.
//!
//! Startup sequence:
//! 1. Parse CLI/config, install tracing (GUI ring buffer + logs/ file).
//! 2. Point the Windows DLL search path at `libs/` (SetDllDirectoryW).
//! 3. Start the USB monitor thread and the TPU worker thread.
//! 4. Start a small Tokio runtime (background threads) for the HTTP server.
//! 5. Run the eframe/egui window on the main thread (or wait for Ctrl+C in
//!    `--headless` mode).
//!
//! Nothing here panics if the hardware, the driver or the DLLs are missing:
//! the problem is shown in the GUI / log and the app keeps polling.

// Release builds are GUI apps (no console window). Debug builds keep the
// console so `cargo run` shows logs.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod api;
mod config;
mod driver;
mod logging;
mod pnp;
mod setup;
mod state;
mod telemetry;
mod tpu_bridge;
mod ui;
mod usb_monitor;

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use parking_lot::Mutex;
use tokio::sync::watch;
use tracing::{error, info, warn};

use crate::state::{ServerStatus, Shared};
use crate::telemetry::Telemetry;
use crate::tpu_bridge::{BridgeSnapshot, Command, WorkerConfig};
use crate::usb_monitor::UsbSnapshot;

fn main() -> Result<()> {
    let cfg = config::load()?;
    let logs = logging::init(&cfg);
    info!(
        "TPU Launcher {} starting from {}",
        env!("CARGO_PKG_VERSION"),
        cfg.base_dir.display()
    );
    if let Some(w) = &cfg.config_warning {
        warn!("config.toml: {w}");
    }

    // `--install-driver`: just launch the elevated installer and exit.
    if cfg.install_driver {
        return driver::launch_elevated_install(&cfg.drivers_dir());
    }

    // `--setup`: unpack/download the runtime before anything loads it.
    if cfg.setup {
        if let Err(e) = setup::run_blocking(&cfg) {
            error!("Setup failed: {e:#}");
        }
    }

    startup_checks(&cfg);
    setup_dll_search_path(&cfg.libs_dir());
    if setup::inventory(&cfg).needs_setup() {
        info!("First run: click \"Run setup\" (or start with --setup) to install the Edge TPU runtime");
    }

    let cfg = Arc::new(cfg);
    let telemetry = Arc::new(Telemetry::new(cfg.rolling_window_seconds));
    // True while the TPU worker holds the device open; the USB monitor then
    // skips its driver probe (the device only allows one owner).
    let claimed = Arc::new(AtomicBool::new(false));

    // --- USB monitor (dedicated thread; libusb has no hotplug on Windows) ---
    let (usb_tx, usb_rx) = watch::channel(UsbSnapshot::default());
    usb_monitor::spawn(
        Duration::from_millis(cfg.usb_poll_interval_ms),
        cfg.disconnect_debounce_polls,
        claimed.clone(),
        usb_tx,
    )
    .context("spawning USB monitor thread")?;

    // --- TPU worker (dedicated thread owning all native handles) ---
    let (bridge_tx, bridge_rx) = watch::channel(BridgeSnapshot::default());
    let (bridge, worker_join) = tpu_bridge::spawn(
        WorkerConfig {
            libs_dir: cfg.libs_dir(),
            clock_pref: cfg.clock_mode,
            warm_up_on_connect: cfg.warm_up_on_connect,
        },
        telemetry.clone(),
        claimed,
        bridge_tx,
    )
    .context("spawning TPU worker thread")?;

    let shared = Shared {
        cfg: cfg.clone(),
        usb_rx: usb_rx.clone(),
        bridge_rx,
        telemetry,
        bridge: bridge.clone(),
        logs,
        server: Arc::new(Mutex::new(ServerStatus::default())),
        setup: Arc::new(setup::SetupState::default()),
    };

    // --- Tokio runtime for the HTTP bridge (background threads) ---
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_name("tpu-launcher-io")
        .enable_all()
        .build()
        .context("building Tokio runtime")?;

    // Forward USB snapshots to the TPU worker queue.
    {
        let mut rx = usb_rx;
        let bridge = bridge.clone();
        rt.spawn(async move {
            loop {
                let snap = rx.borrow_and_update().clone();
                bridge.send(Command::Usb(snap));
                if rx.changed().await.is_err() {
                    break;
                }
            }
        });
    }

    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    rt.spawn(api::serve(shared.clone(), async move {
        let _ = stop_rx.await;
    }));

    // --- Front end ---
    if cfg.headless {
        info!("Headless mode: press Ctrl+C to stop");
        rt.block_on(async {
            let _ = tokio::signal::ctrl_c().await;
        });
    } else if let Err(e) = ui::run(shared) {
        // e.g. no OpenGL driver available. Keep serving headless rather than exiting.
        error!("GUI failed to start ({e}); continuing headless - press Ctrl+C to stop");
        rt.block_on(async {
            let _ = tokio::signal::ctrl_c().await;
        });
    }

    // --- Shutdown ---
    info!("Shutting down");
    let _ = stop_tx.send(());
    bridge.send(Command::Shutdown);
    let _ = worker_join.join(); // releases the TPU cleanly
    rt.shutdown_timeout(Duration::from_secs(2));
    Ok(())
}

/// Log what is (not) in the portable bundle so problems are obvious.
fn startup_checks(cfg: &config::Config) {
    let libs = cfg.libs_dir();
    let dll = |n: &str| if cfg!(windows) { format!("{n}.dll") } else { format!("lib{n}.so") };
    let check = |p: std::path::PathBuf, what: &str| {
        if p.exists() {
            info!("found {what}: {}", p.display());
        } else {
            warn!("missing {what}: {}", p.display());
        }
    };
    check(libs.join(dll("tensorflowlite_c")), "TF Lite C runtime");
    let etpu = ["standard", "max"]
        .iter()
        .map(|d| libs.join(d).join(dll("edgetpu")))
        .chain(std::iter::once(libs.join(dll("edgetpu"))))
        .filter(|p| p.exists())
        .count();
    if etpu == 0 {
        warn!("no edgetpu library found under {}", libs.display());
    }
    // Note: libusb keeps its "lib" prefix on Windows too.
    check(libs.join(if cfg!(windows) { "libusb-1.0.dll" } else { "libusb-1.0.so" }), "libusb (used by edgetpu)");
    if !driver::payload_present(&cfg.drivers_dir()) {
        info!(
            "driver payload not bundled ({}); one-click driver install will be unavailable",
            cfg.drivers_dir().display()
        );
    }
}

/// Make `libs/` part of the DLL search path so edgetpu.dll finds
/// libusb-1.0.dll and the app-local VC++ runtime DLLs.
fn setup_dll_search_path(libs: &Path) {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::System::LibraryLoader::SetDllDirectoryW;
        let wide: Vec<u16> = libs.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        // SAFETY: NUL-terminated UTF-16 path.
        let ok = unsafe { SetDllDirectoryW(wide.as_ptr()) };
        if ok == 0 {
            warn!("SetDllDirectoryW({}) failed", libs.display());
        } else {
            info!("DLL search path includes {}", libs.display());
        }
    }
    #[cfg(not(windows))]
    {
        let _ = libs;
    }
}
