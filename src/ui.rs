//! TPU Launcher status window (eframe / egui, OpenGL via glow - no WebView).
//!
//! Left: the Coral accelerator with its "Coral" LED glow, swapped between the
//! Run_States renders (with a short crossfade) according to the live state:
//!
//! * yellow - disconnected / not detected
//! * green  - connected, idle, ready
//! * blue   - inference running
//! * red    - fault (missing driver / runtime, USB fault, failed open)
//! * unlit  - initializing (firmware upload / re-enumeration)
//!
//! Right: device / runtime / telemetry / bridge readout. Bottom: collapsible
//! live log panel fed by `tracing`.
//!
//! The UI never blocks: it only reads `watch` channels, the telemetry mutex
//! and the log ring buffer, all updated by background threads.

use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Color32, ColorImage, CornerRadius, Layout, Pos2, Rect, RichText, Sense, Stroke,
    TextureHandle, TextureOptions, Vec2,
};
use tracing::Level;

use crate::driver;
use crate::setup::{self, Inventory};
use crate::state::{run_state, RunState, Shared};
use crate::usb_monitor::UsbPhase;

// Run_States renders, pre-trimmed to the device outline (see assets/states/).
const IMG_YELLOW: &[u8] = include_bytes!("../assets/states/coral_yellow.png");
const IMG_GREEN: &[u8] = include_bytes!("../assets/states/coral_green.png");
const IMG_BLUE: &[u8] = include_bytes!("../assets/states/coral_blue.png");
const IMG_RED: &[u8] = include_bytes!("../assets/states/coral_red.png");
const IMG_UNLIT: &[u8] = include_bytes!("../assets/states/coral_unlit.png");
const ICON_ICO: &[u8] = include_bytes!("../TPU_Launcher_Icon.ico");

const CROSSFADE: Duration = Duration::from_millis(260);

// Palette (dark UI; LED colours sampled from the mockups).
const BG: Color32 = Color32::from_rgb(0x11, 0x13, 0x17);
const PANEL: Color32 = Color32::from_rgb(0x17, 0x1a, 0x20);
const CARD: Color32 = Color32::from_rgb(0x1d, 0x21, 0x29);
const TEXT_DIM: Color32 = Color32::from_rgb(0x8a, 0x93, 0xa3);
const TEXT: Color32 = Color32::from_rgb(0xe3, 0xe7, 0xee);

fn state_color(s: RunState) -> Color32 {
    match s {
        RunState::Disconnected => Color32::from_rgb(0xff, 0xd2, 0x3f),
        RunState::Initializing => Color32::from_rgb(0xb8, 0xc0, 0xcc),
        RunState::Ready => Color32::from_rgb(0x3d, 0xf5, 0x6e),
        RunState::Processing => Color32::from_rgb(0x2e, 0xa8, 0xff),
        RunState::Fault => Color32::from_rgb(0xff, 0x45, 0x45),
    }
}

/// Decode an embedded PNG into a GPU texture.
fn load_png(ctx: &egui::Context, name: &str, bytes: &[u8]) -> TextureHandle {
    let img = image::load_from_memory(bytes)
        .expect("embedded state image is a valid PNG")
        .to_rgba8();
    let size = [img.width() as usize, img.height() as usize];
    let color = ColorImage::from_rgba_unmultiplied(size, img.as_raw());
    ctx.load_texture(name, color, TextureOptions::LINEAR)
}

/// Window / taskbar icon from the embedded .ico (largest frame).
fn window_icon() -> Option<egui::IconData> {
    let img = image::load_from_memory_with_format(ICON_ICO, image::ImageFormat::Ico)
        .ok()?
        .to_rgba8();
    Some(egui::IconData {
        width: img.width(),
        height: img.height(),
        rgba: img.into_raw(),
    })
}

struct Textures {
    yellow: TextureHandle,
    green: TextureHandle,
    blue: TextureHandle,
    red: TextureHandle,
    unlit: TextureHandle,
}

impl Textures {
    fn for_state(&self, s: RunState) -> &TextureHandle {
        match s {
            RunState::Disconnected => &self.yellow,
            RunState::Initializing => &self.unlit,
            RunState::Ready => &self.green,
            RunState::Processing => &self.blue,
            RunState::Fault => &self.red,
        }
    }
}

pub struct TpuLauncherApp {
    shared: Shared,
    tex: Textures,
    shown: RunState,
    /// Previous state and when the crossfade from it started.
    fade_from: Option<(RunState, Instant)>,
    log_open: bool,
    log_filter_debug: bool,
    driver_msg: Option<(String, bool)>,
    /// The automatic driver-install prompt already ran this session.
    auto_driver_prompted: bool,
    /// Cached file-system inventory (refreshed every second).
    inventory: (Inventory, Instant),
}

impl TpuLauncherApp {
    fn new(cc: &eframe::CreationContext<'_>, shared: Shared) -> Self {
        let ctx = &cc.egui_ctx;
        let mut v = egui::Visuals::dark();
        v.panel_fill = PANEL;
        v.window_fill = PANEL;
        v.extreme_bg_color = BG;
        v.override_text_color = Some(TEXT);
        ctx.set_visuals(v);

        let shared_cfg = shared.cfg.clone();
        let tex = Textures {
            yellow: load_png(ctx, "coral_yellow", IMG_YELLOW),
            green: load_png(ctx, "coral_green", IMG_GREEN),
            blue: load_png(ctx, "coral_blue", IMG_BLUE),
            red: load_png(ctx, "coral_red", IMG_RED),
            unlit: load_png(ctx, "coral_unlit", IMG_UNLIT),
        };
        Self {
            shared,
            tex,
            shown: RunState::Disconnected,
            fade_from: None,
            log_open: true,
            log_filter_debug: false,
            driver_msg: None,
            auto_driver_prompted: false,
            inventory: (setup::inventory(&shared_cfg), Instant::now()),
        }
    }

    /// Install the USB driver: straight away if the driver package is on
    /// disk, otherwise run setup first (downloads it) and install after.
    fn request_driver_install(&mut self) {
        let drivers = self.shared.cfg.drivers_dir();
        if driver::payload_present(&drivers) {
            self.driver_msg = Some(match driver::launch_elevated_install(&drivers) {
                Ok(()) => (
                    "Driver installer started - accept the UAC prompt. The status updates by itself when it finishes."
                        .into(),
                    true,
                ),
                Err(e) => (format!("{e:#}"), false),
            });
        } else {
            self.driver_msg = Some((
                "Downloading the driver package first, then the installer will start...".into(),
                true,
            ));
            setup::start_with_driver_install(
                self.shared.cfg.clone(),
                self.shared.setup.clone(),
                self.shared.bridge.clone(),
            );
        }
    }

    fn set_state(&mut self, s: RunState) {
        if s != self.shown {
            self.fade_from = Some((self.shown, Instant::now()));
            self.shown = s;
        }
    }

    // ---- Left: the accelerator image with its LED glow ---------------------

    fn device_image(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size();
        let tex = self.tex.for_state(self.shown);
        let [tw, th] = tex.resolution().map(|v| v as f32);
        let scale = (avail.x / tw).min((avail.y - 8.0) / th).min(1.2);
        let size = Vec2::new(tw * scale, th * scale);
        let (outer, _) = ui.allocate_exact_size(avail, Sense::hover());
        let rect = Rect::from_center_size(outer.center(), size);
        let painter = ui.painter_at(outer);

        // Soft ambient halo in the state colour behind the device: many
        // faint concentric discs approximate a radial gradient.
        let c = state_color(self.shown);
        for i in 0..16 {
            let r = size.y * (0.56 - i as f32 * 0.025);
            painter.circle_filled(rect.center(), r, Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 3));
        }

        let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        let t = match self.fade_from {
            Some((from, start)) => {
                let t = (start.elapsed().as_secs_f32() / CROSSFADE.as_secs_f32()).min(1.0);
                if t < 1.0 {
                    painter.image(self.tex.for_state(from).id(), rect, uv, Color32::WHITE);
                    ui.ctx().request_repaint();
                } else {
                    self.fade_from = None;
                }
                t
            }
            None => 1.0,
        };
        painter.image(
            self.tex.for_state(self.shown).id(),
            rect,
            uv,
            Color32::from_white_alpha((t * 255.0) as u8),
        );
    }

    // ---- Right: status readout ---------------------------------------------

    fn status_panel(&mut self, ui: &mut egui::Ui, state: RunState, reason: &str) {
        let usb = self.shared.usb_rx.borrow().clone();
        let bridge = self.shared.bridge_rx.borrow().clone();
        let server = self.shared.server.lock().clone();
        let tel = self
            .shared
            .telemetry
            .snapshot(bridge.clock_mode_str(), usb.link_speed_label());

        // State headline.
        ui.horizontal(|ui| {
            let (r, _) = ui.allocate_exact_size(Vec2::splat(14.0), Sense::hover());
            ui.painter().circle_filled(r.center(), 6.0, state_color(state));
            ui.label(RichText::new(state.label()).size(22.0).strong().color(state_color(state)));
        });
        ui.label(RichText::new(reason).color(TEXT_DIM));
        ui.add_space(6.0);

        // Actionable banners.
        if usb.phase != UsbPhase::Disconnected && usb.driver.is_missing() {
            banner(ui, Color32::from_rgb(0x5a, 0x1d, 0x1d), |ui| {
                ui.label(RichText::new("USB driver not installed").strong());
                if let crate::usb_monitor::DriverStatus::Missing(why) = &usb.driver {
                    ui.label(RichText::new(why).color(TEXT_DIM));
                }
                ui.label("Windows needs the Edge TPU USB driver (one time per PC, needs admin).");
                if self.shared.setup.is_running() {
                    ui.label(RichText::new(self.shared.setup.progress().step).color(TEXT_DIM));
                } else {
                    let label = if driver::payload_present(&self.shared.cfg.drivers_dir()) {
                        "Install USB driver (UAC prompt)…"
                    } else {
                        "Download and install USB driver (UAC prompt)…"
                    };
                    if ui.button(RichText::new(label).strong()).clicked() {
                        self.request_driver_install();
                    }
                }
                if let Some((m, ok)) = &self.driver_msg {
                    ui.label(RichText::new(m).color(if *ok { TEXT } else { state_color(RunState::Fault) }));
                }
            });
        }
        if !bridge.runtime_loaded || self.shared.setup.is_running() || self.inventory.0.needs_setup() {
            self.setup_card(ui, bridge.runtime_error.as_deref());
        }
        if usb.phase != UsbPhase::Disconnected && usb.link_speed.is_bottleneck() {
            banner(ui, Color32::from_rgb(0x4d, 0x42, 0x14), |ui| {
                ui.label(format!(
                    "Running at {} - plug into a USB 3 port with a USB 3 cable for full speed.",
                    usb.link_speed.label()
                ));
            });
        }

        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            section(ui, "Device", |ui| {
                kv(ui, "VID:PID", &usb.vid_pid_label());
                kv(
                    ui,
                    "Mode",
                    match usb.phase {
                        UsbPhase::Disconnected => "—",
                        UsbPhase::Bootloader => "Bootloader / DFU (Global Unichip)",
                        UsbPhase::Runtime => "Edge TPU runtime (Google)",
                    },
                );
                kv(ui, "USB link", usb.link_speed_label());
                kv(ui, "Driver", &usb.driver.label());
            });

            section(ui, "Runtime", |ui| {
                kv(ui, "Clock mode", bridge.clock_mode_str());
                kv(ui, "TPU open", if bridge.tpu_open { "yes" } else { "no" });
                kv(ui, "TF Lite", bridge.tflite_version.as_deref().unwrap_or("—"));
                if let Some(v) = &bridge.edgetpu_version {
                    kv(ui, "libedgetpu", v);
                }
            });

            section(ui, "Telemetry", |ui| {
                kv(ui, "Utilization", &format!("{:.1} %", tel.estimated_utilization_pct));
                // Utilization bar.
                ui.label("");
                let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width().min(220.0), 6.0), Sense::hover());
                ui.painter().rect_filled(r, CornerRadius::same(3), BG);
                let mut fill = r;
                fill.set_width(r.width() * (tel.estimated_utilization_pct as f32 / 100.0));
                ui.painter().rect_filled(fill, CornerRadius::same(3), state_color(RunState::Processing));
                ui.end_row();
                kv(ui, "Inferences / s", &format!("{:.2}", tel.inferences_per_second));
                kv(
                    ui,
                    "Latency avg / last",
                    &format!("{} / {} ms", fmt_ms(tel.latency_ms.avg), fmt_ms(tel.latency_ms.last)),
                );
                kv(
                    ui,
                    "Latency min / max",
                    &format!("{} / {} ms", fmt_ms(tel.latency_ms.min), fmt_ms(tel.latency_ms.max)),
                );
                kv(ui, "Total inferences", &tel.total_inferences.to_string());
                kv(ui, "Session uptime", &fmt_uptime(tel.uptime_seconds));
                kv(ui, "Window", &format!("{} s", tel.rolling_window_seconds));
            });

            section(ui, "Bridge", |ui| {
                ui.label(RichText::new("Address").color(TEXT_DIM));
                match (&server.address, &server.error) {
                    (Some(a), _) => {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(a).monospace());
                            if ui.small_button("Copy").clicked() {
                                ui.ctx().copy_text(a.clone());
                            }
                        });
                    }
                    (None, Some(e)) => {
                        ui.label(RichText::new(e).color(state_color(RunState::Fault)));
                    }
                    (None, None) => {
                        ui.label("starting…");
                    }
                }
                ui.end_row();
                kv(ui, "Loaded models", &bridge.models.len().to_string());
                for m in &bridge.models {
                    kv(
                        ui,
                        &format!("  {}", m.model_id),
                        &format!(
                            "{}{} · {} runs",
                            m.name,
                            if m.attached { "" } else { " (detached)" },
                            m.inference_count
                        ),
                    );
                }
            });
        });
    }

    // ---- First-run setup ---------------------------------------------------

    fn setup_card(&mut self, ui: &mut egui::Ui, runtime_error: Option<&str>) {
        if self.inventory.1.elapsed() > Duration::from_secs(1) {
            self.inventory = (setup::inventory(&self.shared.cfg), Instant::now());
        }
        let inv = self.inventory.0.clone();
        let prog = self.shared.setup.progress();
        let ok = state_color(RunState::Ready);
        let todo = Color32::from_rgb(0x5a, 0x61, 0x6e);

        egui::Frame::new()
            .fill(CARD)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(10.0)
            .stroke(Stroke::new(1.0, state_color(RunState::Processing).gamma_multiply(0.6)))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new("FIRST-RUN SETUP").size(11.0).strong().color(TEXT_DIM));
                ui.add_space(2.0);
                let item = |ui: &mut egui::Ui, done: bool, text: &str| {
                    ui.horizontal(|ui| {
                        let (r, _) = ui.allocate_exact_size(Vec2::splat(12.0), Sense::hover());
                        if done {
                            ui.painter().circle_filled(r.center(), 5.0, ok);
                        } else {
                            ui.painter().circle_stroke(r.center(), 4.5, Stroke::new(1.5, todo));
                        }
                        ui.label(RichText::new(text).color(if done { TEXT } else { TEXT_DIM }));
                    });
                };
                item(
                    ui,
                    inv.tflite,
                    if inv.tflite || inv.tflite_embedded {
                        "TensorFlow Lite runtime (bundled in this exe)"
                    } else {
                        "TensorFlow Lite runtime - NOT bundled in this build"
                    },
                );
                item(ui, inv.edgetpu_standard && inv.edgetpu_max, "Edge TPU runtime, standard + max clock (download)");
                item(ui, inv.libusb, "libusb (download)");
                item(ui, inv.driver_payload, "USB driver package (download)");

                ui.add_space(6.0);
                if prog.running {
                    ui.label(&prog.step);
                    let bar = egui::ProgressBar::new(prog.fraction.unwrap_or(0.0)).desired_height(8.0);
                    ui.add(if prog.fraction.is_some() { bar.show_percentage() } else { bar.animate(true) });
                    ui.ctx().request_repaint_after(Duration::from_millis(50));
                } else {
                    let label = if prog.error.is_some() { "Retry setup" } else { "Run setup" };
                    let btn = egui::Button::new(RichText::new(label).strong().color(Color32::WHITE))
                        .fill(state_color(RunState::Processing).gamma_multiply(0.55));
                    if ui.add(btn).clicked() {
                        self.driver_msg = None;
                        setup::start(self.shared.cfg.clone(), self.shared.setup.clone(), self.shared.bridge.clone());
                    }
                    ui.label(
                        RichText::new("Downloads Google's Edge TPU runtime (~14 MB) from github.com. No admin needed.")
                            .size(11.5)
                            .color(TEXT_DIM),
                    );
                    if let Some(e) = &prog.error {
                        ui.label(RichText::new(e).color(state_color(RunState::Fault)));
                    } else if let (Some(e), true) = (runtime_error, inv.runtime_ready()) {
                        // Files are there but loading failed: show why.
                        ui.label(RichText::new(e).color(state_color(RunState::Fault)));
                    }
                }
                if inv.driver_payload && !prog.running {
                    ui.add_space(4.0);
                    if ui.button("Install USB driver (UAC prompt)…").clicked() {
                        self.request_driver_install();
                    }
                    ui.label(
                        RichText::new("One time per PC. Skip it if the Coral already turns green.")
                            .size(11.5)
                            .color(TEXT_DIM),
                    );
                    if let Some((m, good)) = &self.driver_msg {
                        ui.label(RichText::new(m).color(if *good { TEXT } else { state_color(RunState::Fault) }));
                    }
                }
            });
        ui.add_space(8.0);
    }

    // ---- Bottom: log -------------------------------------------------------

    fn log_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            // ▾/▸ exist in the bundled monospace font (Hack).
            let arrow = if self.log_open { "▾" } else { "▸" };
            if ui
                .add(egui::Button::new(RichText::new(format!("{arrow} Log")).monospace().strong()).frame(false))
                .clicked()
            {
                self.log_open = !self.log_open;
            }
            if self.log_open {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.small_button("Clear").clicked() {
                        self.shared.logs.clear();
                    }
                    ui.checkbox(&mut self.log_filter_debug, "debug");
                });
            }
        });
        if !self.log_open {
            return;
        }
        egui::Frame::new()
            .fill(BG)
            .corner_radius(CornerRadius::same(6))
            .inner_margin(6.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for line in self.shared.logs.recent(400) {
                            if line.level == Level::DEBUG && !self.log_filter_debug || line.level == Level::TRACE {
                                continue;
                            }
                            let color = match line.level {
                                Level::ERROR => Color32::from_rgb(0xff, 0x6b, 0x6b),
                                Level::WARN => Color32::from_rgb(0xff, 0xcc, 0x4d),
                                Level::INFO => TEXT,
                                _ => TEXT_DIM,
                            };
                            ui.label(
                                RichText::new(format!(
                                    "{} {:<5} {:<12} {}",
                                    line.time, line.level, line.target, line.message
                                ))
                                .monospace()
                                .size(11.5)
                                .color(color),
                            );
                        }
                    });
            });
    }
}

impl eframe::App for TpuLauncherApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let usb = self.shared.usb_rx.borrow().clone();
        let bridge = self.shared.bridge_rx.borrow().clone();
        let (state, reason) = run_state(
            &usb,
            &bridge,
            &self.shared.telemetry,
            self.shared.cfg.warm_up_on_connect,
            self.shared.setup.is_running(),
        );
        self.set_state(state);

        // Coral plugged in with no driver: start the one-time install
        // automatically (once per session; disable with auto_install_driver).
        if self.shared.cfg.auto_install_driver
            && !self.auto_driver_prompted
            && usb.phase != UsbPhase::Disconnected
            && usb.driver.is_missing()
            && !self.shared.setup.is_running()
        {
            self.auto_driver_prompted = true;
            tracing::info!("USB driver missing - starting the one-time driver install (UAC prompt)");
            self.request_driver_install();
        }

        egui::Panel::bottom("log")
            .resizable(self.log_open)
            .default_size(170.0)
            .show(ui, |ui| {
                ui.add_space(4.0);
                self.log_panel(ui);
            });

        egui::Panel::left("device")
            .resizable(false)
            .exact_size(240.0)
            .show(ui, |ui| self.device_image(ui));

        egui::CentralPanel::default().show(ui, |ui| {
            ui.add_space(4.0);
            self.status_panel(ui, state, &reason);
        });

        // Telemetry and USB state change without UI input: refresh ~8x/s
        // (cheap - nothing here blocks), faster while processing.
        let every = if state == RunState::Processing { 60 } else { 125 };
        ui.ctx().request_repaint_after(Duration::from_millis(every));
    }
}

// ---- small widgets ---------------------------------------------------------

fn banner(ui: &mut egui::Ui, fill: Color32, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(fill)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(8.0)
        .stroke(Stroke::new(1.0, fill.gamma_multiply(1.6)))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        });
    ui.add_space(6.0);
}

fn section(ui: &mut egui::Ui, title: &str, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(CARD)
        .corner_radius(CornerRadius::same(8))
        .inner_margin(10.0)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(title.to_uppercase()).size(11.0).strong().color(TEXT_DIM));
            ui.add_space(2.0);
            egui::Grid::new(title)
                .num_columns(2)
                .spacing([14.0, 4.0])
                .min_col_width(110.0)
                .show(ui, add);
        });
    ui.add_space(8.0);
}

fn kv(ui: &mut egui::Ui, k: &str, v: &str) {
    ui.label(RichText::new(k).color(TEXT_DIM));
    ui.label(RichText::new(v).monospace());
    ui.end_row();
}

fn fmt_ms(v: Option<f64>) -> String {
    v.map_or_else(|| "—".into(), |x| format!("{x:.2}"))
}

fn fmt_uptime(s: u64) -> String {
    if s == 0 {
        return "—".into();
    }
    format!("{:02}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60)
}

/// Open the window and block until it is closed.
pub fn run(shared: Shared) -> Result<(), eframe::Error> {
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("TPU Launcher")
        .with_app_id("TPU_Launcher")
        .with_inner_size([720.0, 680.0])
        .with_min_inner_size([600.0, 560.0]);
    if let Some(icon) = window_icon() {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions {
        viewport,
        centered: true,
        ..Default::default()
    };
    eframe::run_native(
        "TPU Launcher",
        options,
        Box::new(move |cc| Ok(Box::new(TpuLauncherApp::new(cc, shared)))),
    )
}
