//! Configuration: `config.toml` next to the executable, overridden by CLI flags.

use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result};
use clap::Parser;
use serde::Deserialize;

/// Which `edgetpu.dll` build to load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClockPref {
    /// `libs/standard/edgetpu.dll` if present, else `libs/max/`, else `libs/edgetpu.dll`.
    Auto,
    /// Throttled ("reduced operating frequency") build.
    Standard,
    /// "Maximum operating frequency" build. The device can get very hot.
    Max,
}

impl FromStr for ClockPref {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "standard" | "std" | "throttled" => Ok(Self::Standard),
            "max" | "maximum" | "direct" => Ok(Self::Max),
            other => Err(format!("invalid clock mode '{other}' (expected auto|standard|max)")),
        }
    }
}

/// Command-line flags. Anything given here wins over `config.toml`.
#[derive(Debug, Parser)]
#[command(name = "TPU_Launcher", version, about = "Portable bridge daemon for the Google Coral USB Accelerator")]
pub struct Cli {
    /// Port for the local HTTP bridge (always bound to 127.0.0.1).
    #[arg(long)]
    pub port: Option<u16>,

    /// Path to a config file (default: config.toml next to the exe).
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// edgetpu.dll variant: auto | standard | max.
    #[arg(long)]
    pub clock_mode: Option<ClockPref>,

    /// Rolling telemetry window in seconds.
    #[arg(long)]
    pub window: Option<u64>,

    /// Run without the GUI (pure background daemon; stop with Ctrl+C).
    #[arg(long)]
    pub headless: bool,

    /// Launch the bundled driver installer (UAC prompt) and exit.
    #[arg(long)]
    pub install_driver: bool,

    /// Run first-run setup (unpack bundled DLLs, download Google's Edge TPU
    /// runtime) before starting.
    #[arg(long)]
    pub setup: bool,

    /// tracing filter, e.g. "debug" or "tpu_launcher=debug,info".
    #[arg(long)]
    pub log_level: Option<String>,
}

/// Values that may appear in `config.toml`. All optional.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct FileConfig {
    port: Option<u16>,
    clock_mode: Option<String>,
    rolling_window_seconds: Option<u64>,
    usb_poll_interval_ms: Option<u64>,
    disconnect_debounce_polls: Option<u32>,
    warm_up_on_connect: Option<bool>,
    auto_install_driver: Option<bool>,
    max_body_mb: Option<usize>,
    log_level: Option<String>,
}

/// Fully-resolved runtime configuration.
#[derive(Debug, Clone)]
pub struct Config {
    /// Folder containing the executable (root of the portable bundle).
    pub base_dir: PathBuf,
    pub port: u16,
    pub clock_mode: ClockPref,
    pub rolling_window_seconds: u64,
    pub usb_poll_interval_ms: u64,
    pub disconnect_debounce_polls: u32,
    pub warm_up_on_connect: bool,
    /// Offer the driver install (UAC prompt) automatically, once per session.
    pub auto_install_driver: bool,
    pub max_body_mb: usize,
    pub log_level: String,
    pub headless: bool,
    pub install_driver: bool,
    pub setup: bool,
    /// Non-fatal problem reading config.toml, reported once logging is up.
    pub config_warning: Option<String>,
}

impl Config {
    pub fn libs_dir(&self) -> PathBuf {
        self.base_dir.join("libs")
    }
    pub fn drivers_dir(&self) -> PathBuf {
        self.base_dir.join("drivers")
    }
    pub fn logs_dir(&self) -> PathBuf {
        self.base_dir.join("logs")
    }
}

/// Root of the portable bundle (where `libs\`, `drivers\`, `config.toml` live).
///
/// Normally the folder containing the executable. When the exe is run from a
/// Cargo build folder (`<project>\target\...\release\TPU_Launcher.exe`) and
/// has no `libs\` of its own, the project root is used instead, so
/// `cargo run` / a freshly built exe finds the DLLs in `<project>\libs\`.
pub fn exe_dir() -> PathBuf {
    let dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."));
    if dir.join("libs").is_dir() {
        return dir;
    }
    // Inside a `target` folder? Walk up to the directory holding Cargo.toml.
    let in_target = dir.components().any(|c| c.as_os_str().eq_ignore_ascii_case("target"));
    if in_target {
        if let Some(root) = dir
            .ancestors()
            .find(|a| a.join("Cargo.toml").is_file() && a.join("libs").is_dir())
        {
            return root.to_path_buf();
        }
    }
    dir
}

/// Parse CLI flags and merge them over `config.toml`.
pub fn load() -> Result<Config> {
    let cli = Cli::parse();
    let base_dir = exe_dir();
    let path = cli.config.clone().unwrap_or_else(|| base_dir.join("config.toml"));

    // A broken config file should never stop the app from starting: fall back
    // to defaults and surface the problem in the log panel.
    let (file, config_warning) = match std::fs::read_to_string(&path) {
        Ok(text) => match toml::from_str::<FileConfig>(&text)
            .with_context(|| format!("parsing {}", path.display()))
        {
            Ok(f) => (f, None),
            Err(e) => (FileConfig::default(), Some(format!("{e:#}; using defaults"))),
        },
        Err(_) => (FileConfig::default(), None), // no file = defaults
    };

    Ok(merge(cli, file, base_dir, config_warning))
}

fn merge(cli: Cli, file: FileConfig, base_dir: PathBuf, mut config_warning: Option<String>) -> Config {
    // clock_mode: CLI flag > config.toml > auto.
    let file_clock = match file.clock_mode.as_deref().map(ClockPref::from_str) {
        Some(Ok(c)) => Some(c),
        Some(Err(e)) => {
            config_warning = Some(format!("config.toml: {e}; using auto"));
            None
        }
        None => None,
    };
    Config {
        base_dir,
        port: cli.port.or(file.port).unwrap_or(8765),
        clock_mode: cli.clock_mode.or(file_clock).unwrap_or(ClockPref::Auto),
        rolling_window_seconds: cli
            .window
            .or(file.rolling_window_seconds)
            .unwrap_or(10)
            .clamp(1, 3600),
        usb_poll_interval_ms: file.usb_poll_interval_ms.unwrap_or(750).clamp(100, 10_000),
        disconnect_debounce_polls: file.disconnect_debounce_polls.unwrap_or(4).clamp(1, 50),
        warm_up_on_connect: file.warm_up_on_connect.unwrap_or(true),
        auto_install_driver: file.auto_install_driver.unwrap_or(true),
        max_body_mb: file.max_body_mb.unwrap_or(256).clamp(1, 4096),
        log_level: cli
            .log_level
            .or(file.log_level)
            .unwrap_or_else(|| "info".to_string()),
        headless: cli.headless,
        install_driver: cli.install_driver,
        setup: cli.setup,
        config_warning,
    }
}
