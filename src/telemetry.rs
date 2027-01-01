//! Software-side telemetry.
//!
//! The Coral USB Accelerator exposes no hardware counters over USB
//! (temperature, clock, current draw, utilization), so the bridge measures
//! what it can itself: every `TfLiteInterpreterInvoke` is timed and recorded
//! here. All statistics are computed over a rolling window.
//!
//! Thread-safe: shared as `Arc<Telemetry>` between the TPU worker (writer),
//! the HTTP API and the GUI (readers).

use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde::Serialize;

/// One completed inference.
#[derive(Debug, Clone)]
struct Sample {
    /// When the inference finished.
    end: Instant,
    /// How long `Invoke` took.
    duration_ms: f64,
    model_id: String,
}

#[derive(Debug, Default)]
struct Inner {
    samples: VecDeque<Sample>,
    total_inferences: u64,
    last_latency_ms: Option<f64>,
    last_end: Option<Instant>,
    /// Start of the current Coral USB session (device opened / initialized).
    session_start: Option<Instant>,
    /// An inference is running right now.
    busy: bool,
}

pub struct Telemetry {
    window: Duration,
    inner: Mutex<Inner>,
}

/// min / avg / max / last latency in milliseconds. `None` serializes to null.
#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct LatencyStats {
    pub min: Option<f64>,
    pub avg: Option<f64>,
    pub max: Option<f64>,
    pub last: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct ModelStats {
    pub inferences_in_window: u64,
    pub inferences_per_second: f64,
    pub latency_ms: LatencyStats,
}

/// The `telemetry` object returned by `GET /status` (and shown in the GUI).
#[derive(Debug, Clone, Default, Serialize)]
pub struct TelemetrySnapshot {
    pub runtime_clock_mode: String,
    pub usb_link_speed: String,
    pub uptime_seconds: u64,
    pub total_inferences: u64,
    pub rolling_window_seconds: u64,
    pub estimated_utilization_pct: f64,
    pub inferences_per_second: f64,
    pub latency_ms: LatencyStats,
    /// Per-model breakdown (only models with samples in the window).
    pub per_model: BTreeMap<String, ModelStats>,
}

impl Telemetry {
    pub fn new(window_seconds: u64) -> Self {
        Self {
            window: Duration::from_secs(window_seconds.max(1)),
            inner: Mutex::new(Inner::default()),
        }
    }

    /// Mark the start of an inference (drives the blue "processing" LED).
    pub fn begin_inference(&self) {
        self.inner.lock().busy = true;
    }

    /// Record a finished inference.
    pub fn record(&self, model_id: &str, duration_ms: f64) {
        self.record_at(model_id, duration_ms, Instant::now());
    }

    /// Mark an inference that failed (no latency sample, but no longer busy).
    pub fn abort_inference(&self) {
        self.inner.lock().busy = false;
    }

    fn record_at(&self, model_id: &str, duration_ms: f64, end: Instant) {
        let mut g = self.inner.lock();
        g.busy = false;
        g.total_inferences += 1;
        g.last_latency_ms = Some(duration_ms);
        g.last_end = Some(end);
        g.samples.push_back(Sample {
            end,
            duration_ms,
            model_id: model_id.to_string(),
        });
        Self::prune(&mut g.samples, end, self.window);
    }

    /// The device was opened / firmware initialized.
    pub fn session_started(&self) {
        let mut g = self.inner.lock();
        if g.session_start.is_none() {
            g.session_start = Some(Instant::now());
        }
    }

    /// The device went away.
    pub fn session_ended(&self) {
        let mut g = self.inner.lock();
        g.session_start = None;
        g.busy = false;
    }

    /// True while an inference is running, or if one finished within `hold`
    /// (so that sub-millisecond inferences still visibly flash the blue LED).
    pub fn is_processing(&self, hold: Duration) -> bool {
        let g = self.inner.lock();
        g.busy || g.last_end.is_some_and(|t| t.elapsed() < hold)
    }

    fn prune(samples: &mut VecDeque<Sample>, now: Instant, window: Duration) {
        // A sample can still overlap the window if it *ended* inside it.
        while samples
            .front()
            .is_some_and(|s| now.saturating_duration_since(s.end) > window)
        {
            samples.pop_front();
        }
    }

    pub fn snapshot(&self, runtime_clock_mode: &str, usb_link_speed: &str) -> TelemetrySnapshot {
        self.snapshot_at(runtime_clock_mode, usb_link_speed, Instant::now())
    }

    fn snapshot_at(&self, clock: &str, link: &str, now: Instant) -> TelemetrySnapshot {
        let mut g = self.inner.lock();
        Self::prune(&mut g.samples, now, self.window);

        let window_s = self.window.as_secs_f64();
        let window_start = now.checked_sub(self.window);

        // Duty cycle: sum of busy time that falls inside the window. An
        // inference that started before the window only contributes the part
        // that overlaps it.
        let busy_ms: f64 = g
            .samples
            .iter()
            .map(|s| match window_start {
                Some(ws) => {
                    let in_window_ms = s.end.saturating_duration_since(ws).as_secs_f64() * 1000.0;
                    s.duration_ms.min(in_window_ms)
                }
                None => s.duration_ms,
            })
            .sum();
        let utilization = (busy_ms / (window_s * 1000.0) * 100.0).clamp(0.0, 100.0);

        let all: Vec<f64> = g.samples.iter().map(|s| s.duration_ms).collect();
        let mut latency = stats(&all);
        latency.last = g.last_latency_ms.map(round3);

        let mut per_model: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for s in &g.samples {
            per_model
                .entry(s.model_id.clone())
                .or_default()
                .push(s.duration_ms);
        }
        let last_by_model: BTreeMap<&str, f64> = g
            .samples
            .iter()
            .map(|s| (s.model_id.as_str(), s.duration_ms))
            .collect(); // later samples overwrite earlier ones
        let per_model = per_model
            .into_iter()
            .map(|(id, v)| {
                let mut l = stats(&v);
                l.last = last_by_model.get(id.as_str()).copied().map(round3);
                let st = ModelStats {
                    inferences_in_window: v.len() as u64,
                    inferences_per_second: round3(v.len() as f64 / window_s),
                    latency_ms: l,
                };
                (id, st)
            })
            .collect();

        TelemetrySnapshot {
            runtime_clock_mode: clock.to_string(),
            usb_link_speed: link.to_string(),
            uptime_seconds: g.session_start.map_or(0, |t| now.saturating_duration_since(t).as_secs()),
            total_inferences: g.total_inferences,
            rolling_window_seconds: self.window.as_secs(),
            estimated_utilization_pct: round3(utilization),
            inferences_per_second: round3(g.samples.len() as f64 / window_s),
            latency_ms: latency,
            per_model,
        }
    }
}

fn stats(v: &[f64]) -> LatencyStats {
    if v.is_empty() {
        return LatencyStats::default();
    }
    let min = v.iter().copied().fold(f64::INFINITY, f64::min);
    let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let avg = v.iter().sum::<f64>() / v.len() as f64;
    LatencyStats {
        min: Some(round3(min)),
        avg: Some(round3(avg)),
        max: Some(round3(max)),
        last: None,
    }
}

fn round3(x: f64) -> f64 {
    // `+ 0.0` turns -0.0 (e.g. the sum of an empty iterator) into 0.0.
    (x * 1000.0).round() / 1000.0 + 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_is_zero() {
        let t = Telemetry::new(10);
        let s = t.snapshot("standard", "USB 3.0");
        assert_eq!(s.estimated_utilization_pct, 0.0);
        assert_eq!(s.inferences_per_second, 0.0);
        assert_eq!(s.latency_ms, LatencyStats::default());
        assert_eq!(s.total_inferences, 0);
    }

    #[test]
    fn utilization_and_ips() {
        let t = Telemetry::new(10);
        let base = Instant::now();
        // 100 inferences of 20 ms each = 2000 ms busy over a 10 s window = 20 %.
        for i in 0..100 {
            t.record_at("m1", 20.0, base + Duration::from_millis(50 * i));
        }
        let now = base + Duration::from_millis(5000);
        let s = t.snapshot_at("max", "x", now);
        assert!((s.estimated_utilization_pct - 20.0).abs() < 1e-9, "{}", s.estimated_utilization_pct);
        assert!((s.inferences_per_second - 10.0).abs() < 1e-9);
        assert_eq!(s.latency_ms.avg, Some(20.0));
        assert_eq!(s.latency_ms.last, Some(20.0));
        assert_eq!(s.per_model["m1"].inferences_in_window, 100);
    }

    #[test]
    fn utilization_is_clamped_and_window_prunes() {
        let t = Telemetry::new(1);
        let base = Instant::now();
        t.record_at("a", 5000.0, base + Duration::from_secs(2));
        let s = t.snapshot_at("x", "x", base + Duration::from_secs(2));
        assert_eq!(s.estimated_utilization_pct, 100.0);
        // 3 s later the sample is outside the 1 s window.
        let s = t.snapshot_at("x", "x", base + Duration::from_secs(5));
        assert_eq!(s.inferences_per_second, 0.0);
        assert_eq!(s.total_inferences, 1);
        assert_eq!(s.latency_ms.last, Some(5000.0)); // last survives the window
    }

    #[test]
    fn partial_overlap_counts_only_in_window_part() {
        let t = Telemetry::new(10);
        let base = Instant::now();
        // Snapshot taken 9.5 s after the inference ended, so only the last
        // 500 ms of it falls inside the 10 s window.
        t.record_at("a", 2000.0, base + Duration::from_secs(20));
        let s = t.snapshot_at("x", "x", base + Duration::from_millis(29_500));
        // Only 500 ms of the 2000 ms inference overlaps the window: 5 %.
        assert!((s.estimated_utilization_pct - 5.0).abs() < 1e-9, "{}", s.estimated_utilization_pct);
    }
}
