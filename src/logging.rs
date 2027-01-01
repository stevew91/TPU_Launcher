//! tracing setup: a ring buffer feeding the GUI log panel, plus a plain-text
//! log file in `logs/tpu_launcher.log` (useful in headless mode and because
//! the release exe has no console window).

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::Arc;

use parking_lot::Mutex;
use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};

use crate::config::Config;

/// Max lines kept for the GUI.
const LOG_CAPACITY: usize = 600;

#[derive(Debug, Clone)]
pub struct LogLine {
    pub time: String,
    pub level: Level,
    pub target: String,
    pub message: String,
}

/// Shared, bounded log buffer read by the UI.
#[derive(Clone, Default)]
pub struct LogBuffer {
    inner: Arc<Mutex<VecDeque<LogLine>>>,
}

impl LogBuffer {
    fn push(&self, line: LogLine) {
        let mut q = self.inner.lock();
        if q.len() >= LOG_CAPACITY {
            q.pop_front();
        }
        q.push_back(line);
    }

    /// Copy out the most recent `n` lines (oldest first).
    pub fn recent(&self, n: usize) -> Vec<LogLine> {
        let q = self.inner.lock();
        q.iter().skip(q.len().saturating_sub(n)).cloned().collect()
    }

    pub fn clear(&self) {
        self.inner.lock().clear();
    }
}

/// tracing Layer that formats events into the [`LogBuffer`].
struct BufferLayer {
    buf: LogBuffer,
}

#[derive(Default)]
struct MsgVisitor {
    message: String,
    fields: String,
}

impl Visit for MsgVisitor {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message.push_str(value);
        } else {
            let _ = write!(self.fields, " {}={}", field.name(), value);
        }
    }
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            let _ = write!(self.message, "{value:?}");
        } else {
            let _ = write!(self.fields, " {}={:?}", field.name(), value);
        }
    }
}

impl<S: Subscriber> Layer<S> for BufferLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        let mut v = MsgVisitor::default();
        event.record(&mut v);
        let meta = event.metadata();
        self.buf.push(LogLine {
            time: chrono::Local::now().format("%H:%M:%S%.3f").to_string(),
            level: *meta.level(),
            // Short target: "tpu_launcher::usb_monitor" -> "usb_monitor".
            target: meta
                .target()
                .rsplit("::")
                .next()
                .unwrap_or(meta.target())
                .to_string(),
            message: format!("{}{}", v.message, v.fields),
        });
    }
}

/// Install the global subscriber. Returns the buffer the GUI reads from.
pub fn init(cfg: &Config) -> LogBuffer {
    let buf = LogBuffer::default();

    // A bare level ("info", "debug") also quiets the chatty windowing crates;
    // a full directive ("tpu_launcher=debug,winit=info") is used as given.
    let directive = if cfg.log_level.contains('=') {
        cfg.log_level.clone()
    } else {
        format!(
            "{},winit=error,eframe=warn,egui_glow=warn,egui_winit=warn,glutin=warn,hyper=warn",
            cfg.log_level
        )
    };
    let filter = EnvFilter::try_new(directive).unwrap_or_else(|_| EnvFilter::new("info"));

    // Log file is best-effort: a read-only folder must not stop the app.
    let file_layer = std::fs::create_dir_all(cfg.logs_dir())
        .ok()
        .and_then(|_| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(cfg.logs_dir().join("tpu_launcher.log"))
                .ok()
        })
        .map(|f| {
            tracing_subscriber::fmt::layer()
                .with_ansi(false)
                .with_writer(std::sync::Mutex::new(f))
        });

    // Console output (visible in debug builds / when started from a terminal).
    let stderr_layer = tracing_subscriber::fmt::layer().with_writer(std::io::stderr);

    tracing_subscriber::registry()
        .with(filter)
        .with(BufferLayer { buf: buf.clone() })
        .with(file_layer)
        .with(stderr_layer)
        .init();

    buf
}
