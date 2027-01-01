//! Shared application handles and the single source of truth for the
//! LED run state (used by both the GUI and `GET /status`).

use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use serde::Serialize;
use tokio::sync::watch;

use crate::config::Config;
use crate::logging::LogBuffer;
use crate::setup::SetupState;
use crate::telemetry::Telemetry;
use crate::tpu_bridge::{BridgeHandle, BridgeSnapshot};
use crate::usb_monitor::{DriverStatus, UsbPhase, UsbSnapshot};

/// How long the blue LED stays lit after an inference finishes, so that
/// millisecond-scale inferences are still visible.
pub const PROCESSING_HOLD: Duration = Duration::from_millis(300);

/// The run state shown by the "Coral" LED glow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RunState {
    /// Yellow: no accelerator on the bus.
    Disconnected,
    /// Unlit: present, firmware loading / re-enumerating.
    Initializing,
    /// Green: idle and ready.
    Ready,
    /// Blue: an inference is running.
    Processing,
    /// Red: missing driver, missing runtime DLLs, USB fault, failed open.
    Fault,
}

impl RunState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Disconnected => "Disconnected",
            Self::Initializing => "Initializing",
            Self::Ready => "Ready",
            Self::Processing => "Processing",
            Self::Fault => "Fault",
        }
    }
}

/// Status of the local HTTP server.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ServerStatus {
    pub address: Option<String>,
    pub error: Option<String>,
}

/// Everything the GUI and the API need, cheaply cloneable.
#[derive(Clone)]
pub struct Shared {
    pub cfg: Arc<Config>,
    pub usb_rx: watch::Receiver<UsbSnapshot>,
    pub bridge_rx: watch::Receiver<BridgeSnapshot>,
    pub telemetry: Arc<Telemetry>,
    pub bridge: BridgeHandle,
    pub logs: LogBuffer,
    pub server: Arc<Mutex<ServerStatus>>,
    pub setup: Arc<SetupState>,
}

/// Derive the overall run state and a one-line reason.
pub fn run_state(
    usb: &UsbSnapshot,
    bridge: &BridgeSnapshot,
    telemetry: &Telemetry,
    warm_up: bool,
    setup_running: bool,
) -> (RunState, String) {
    if setup_running {
        return (RunState::Initializing, "Running first-time setup".into());
    }
    // --- Faults first -------------------------------------------------------
    if bridge.runtime_error.is_some() {
        return (RunState::Fault, "Setup required - click Run setup".into());
    }
    if let Some(e) = &usb.error {
        return (RunState::Fault, e.clone());
    }
    if usb.phase != UsbPhase::Disconnected {
        match &usb.driver {
            DriverStatus::Missing(m) => return (RunState::Fault, format!("Driver missing: {m}")),
            DriverStatus::Error(m) => return (RunState::Fault, format!("USB fault: {m}")),
            _ => {}
        }
        if let Some(e) = &bridge.device_error {
            return (RunState::Fault, e.clone());
        }
    }

    // --- Normal lifecycle ---------------------------------------------------
    if usb.phase == UsbPhase::Disconnected {
        return (RunState::Disconnected, "Coral USB Accelerator not detected - waiting for it".into());
    }
    if telemetry.is_processing(PROCESSING_HOLD) {
        return (RunState::Processing, "Running inference".into());
    }
    if usb.re_enumerating {
        return (RunState::Initializing, "Device re-enumerating".into());
    }
    if usb.phase == UsbPhase::Bootloader && warm_up {
        return (RunState::Initializing, "Loading Edge TPU firmware".into());
    }
    if warm_up && !bridge.tpu_open {
        return (RunState::Initializing, "Opening Edge TPU".into());
    }
    (RunState::Ready, "Idle - ready for inference".into())
}
