<p align="center">
  <img src="TPU_Launcher_Icon.png" alt="TPU Launcher icon" width="128">
</p>

<h1 align="center">TPU Launcher</h1>

<p align="center">
  Portable Windows bridge for the Google Coral USB Accelerator (Edge TPU), written in Rust.
</p>

A portable, plug-and-play bridge for the **Google Coral USB Accelerator** on 64-bit Windows.
TPU Launcher runs as a small status window (or a headless daemon) and exposes the Edge TPU
over a local HTTP API on `127.0.0.1`. Client apps in Python, C#, Node.js, Rust or anything
else that speaks HTTP can load models and run inference without installing Python, pycoral,
tflite_runtime or the Visual C++ Redistributable.

<p align="center">
  <img src="Screenshot.png" alt="TPU Launcher showing a Coral USB Accelerator ready, with live telemetry" width="720">
</p>

## Features

- **Single self-installing exe:** the TF Lite C runtime and VC++ runtime are embedded at
  build time. A **Run setup** button downloads Google's Edge TPU runtime, with no admin
  rights needed.
- **Driver detection and install:** it detects a Coral with no driver (Device Manager
  code 28) and installs the WinUSB/UsbDk driver with one UAC prompt.
- **Live status GUI:** egui window with no WebView. The "Coral" LED glow shows the state
  (table below).
- **Device lifecycle:** handles the DFU bootloader (`1a6e:089a`) → runtime (`18d1:9302`)
  re-enumeration, hot-plug, and automatic model re-attach after reconnect.
- **USB link speed:** shows whether the device is on USB 3.0 SuperSpeed or USB 2.0 and warns
  about bottlenecked ports or cables.
- **Software telemetry:** duty-cycle utilization, inferences/sec and min/avg/max/last
  latency over a rolling window, with a per-model breakdown.
- **Safe concurrency:** every inference is serialized through one worker thread with a
  bounded queue, because the Edge TPU runs one inference at a time.
- **Clock modes:** standard (throttled) and max-frequency `edgetpu.dll` builds, selectable
  in `config.toml` or on the command line.

The "Coral" LED glow shows the live state:

| Glow   | State                                                                 |
|--------|-----------------------------------------------------------------------|
| Yellow | Disconnected / not detected                                           |
| Unlit  | Initializing (firmware upload, re-enumeration)                        |
| Green  | Connected and idle, ready                                             |
| Blue   | Inference running                                                     |
| Red    | Fault: missing driver, missing runtime DLLs, USB fault, failed open   |

## Project layout

```
TPU_Launcher\
├─ Cargo.toml                  crate "tpu_launcher", binary "TPU_Launcher"
├─ .cargo\config.toml          x86_64-pc-windows-msvc + static CRT (+crt-static)
├─ build.rs                    embeds TPU_Launcher_Icon.ico + VERSIONINFO
├─ config.toml                 runtime configuration (copied next to the exe)
├─ TPU_Launcher_Icon.ico       app icon (exe resource + window icon)
├─ TPU_Launcher_Icon.png       icon artwork (README header)
├─ Screenshot.png              README screenshot
├─ Coral_TPU.png               unlit device render
├─ Run_States\                 original LED-glow mockups (Coral_{Yellow,Green,Blue,Red}.png)
├─ assets\states\              trimmed copies embedded in the exe (scripts\prepare_assets.py)
├─ src\
│  ├─ main.rs                  startup checks, DLL path, threads, Tokio, window
│  ├─ ui.rs                    eframe/egui GUI
│  ├─ usb_monitor.rs           VID/PID detection, DFU→runtime, link speed, driver probe
│  ├─ telemetry.rs             rolling-window duty cycle / IPS / latency (unit-tested)
│  ├─ tpu_bridge.rs            libedgetpu + TF Lite C FFI, models, inference worker
│  ├─ api.rs                   Axum HTTP endpoints
│  ├─ state.rs                 shared handles + LED state logic
│  ├─ driver.rs                elevated driver installer launch
│  ├─ setup.rs                 first-run setup: embedded DLLs + runtime download
│  ├─ config.rs, logging.rs
├─ libs\                       runtime DLLs (filled by setup_runtime.cmd / build_tflite_c.cmd)
├─ drivers\install_driver.ps1  UsbDk + Coral .inf installer (UAC)
├─ setup_runtime.cmd           download Edge TPU runtime -> libs\, drivers\
├─ build_tflite_c.cmd          build tensorflowlite_c.dll (TF v2.5.0) -> libs\
├─ package.cmd                 build + assemble portable folder + zip
├─ publish_github.cmd          git init + private GitHub repo + push (GitHub CLI)
├─ scripts\*.ps1               the scripts behind the .cmd files
└─ test_client.py              stdlib-only end-to-end test
```

## Getting started (developer machine)

Run each command on its own. Each step is a `.cmd` file in the project root, so PowerShell's
execution policy doesn't get in the way. You can also double-click them in Explorer.

**Prerequisites:** Rust (MSVC toolchain), Visual Studio 2019/2022 with *Desktop development
with C++*, and Git.

**1. Get Google's Edge TPU runtime** (downloads `edgetpu_runtime_20221024.zip` from Google's
[libedgetpu release](https://github.com/google-coral/libedgetpu/releases) and fills `libs\`
and `drivers\`):

```bat
setup_runtime.cmd
```

**2. Build `tensorflowlite_c.dll`** (Google doesn't ship it for Windows; this builds
TensorFlow v2.5.0's TF Lite C API with CMake and copies it to `libs\`). The first run takes a
while:

```bat
build_tflite_c.cmd
```

> **Use v2.5.0.** `edgetpu.dll` returns a `TfLiteDelegate*` whose layout must match the TF Lite
> inside `tensorflowlite_c.dll`. The final libedgetpu release was built against TF 2.5.0. A
> mismatched pair usually fails in `TfLiteInterpreterCreate` or crashes in `Invoke`.

**3. Build and run:**

```bat
cargo build --release
target\x86_64-pc-windows-msvc\release\TPU_Launcher.exe
```

`.cargo\config.toml` comes from `scripts\cargo-config.toml` (`package.cmd` installs it if
missing). When the exe runs from inside `target\`, it uses the project's `libs\`,
`drivers\` and `config.toml`, so you don't need to copy anything to test.

**4. Make the portable zip:**

```bat
package.cmd
```

This produces `dist\TPU_Launcher\` and `dist\TPU_Launcher_portable.zip`:

```
TPU_Launcher\
  TPU_Launcher.exe  config.toml  test_client.py  README.md
  libs\tensorflowlite_c.dll  libs\libusb-1.0.dll
  libs\standard\edgetpu.dll  libs\max\edgetpu.dll
  libs\msvcp140.dll  libs\vcruntime140.dll  libs\vcruntime140_1.dll
  drivers\install_driver.ps1  drivers\edgetpu_runtime\{usbdk,coral_accelerator_windows}\
```

Optional arguments go after the `.cmd` name, e.g.
`package.cmd -EdgeTpuRuntime C:\dl\edgetpu_runtime_20221024.zip -TfLiteDll D:\x\tensorflowlite_c.dll`.

**App-local VC++ runtime:** `TPU_Launcher.exe` itself links the CRT statically. `edgetpu.dll`
and `tensorflowlite_c.dll` use the dynamic MSVC runtime, so the scripts copy `msvcp140.dll`,
`vcruntime140.dll` and `vcruntime140_1.dll` from your Visual Studio redist folder into `libs\`.
Microsoft permits this app-local deployment, and end users then don't need the redistributable.

## End users

There are two ways to ship it:

* **Single exe** (`dist\TPU_Launcher.exe`). `tensorflowlite_c.dll` and the VC++ runtime are
  embedded in it at build time. On first start the window shows a **First-run setup** card.
  **Run setup** unpacks those DLLs and downloads Google's Edge TPU runtime (~14 MB) from
  github.com into `libs\` and `drivers\` next to the exe. That needs no admin rights and no
  restart. For offline PCs, put `edgetpu_runtime_20221024.zip` in a `downloads\` folder next
  to the exe first. Headless: `TPU_Launcher.exe --setup`.
* **Portable zip** (`dist\TPU_Launcher_portable.zip`). Everything is already unpacked, so no
  download is needed.

Either way, keep the exe in a folder you can write to (not `Program Files`). Then plug in the
Coral. On a PC that has never had the Edge TPU driver, the glow turns **red** with
*USB driver not installed*. Click **Install USB driver (UAC prompt)…** and accept the prompt,
once per PC. The glow goes green on its own once Windows binds the driver; re-plug the device
if it doesn't. Clients talk to `http://127.0.0.1:8765`.

A kernel driver needs admin rights once. Everything else runs from the folder without being
installed.

> **Rebuild after `build_tflite_c.cmd`:** build.rs only embeds `libs\tensorflowlite_c.dll` if it
> exists when you run `cargo build`. If it's missing, the build prints a warning and the setup
> card says *NOT bundled in this build*.

## Configuration

`config.toml` next to the exe (all optional). CLI flags override it:

```
TPU_Launcher.exe --port 9000 --clock-mode max --window 30 --log-level debug
TPU_Launcher.exe --headless          # no window; Ctrl+C to stop
TPU_Launcher.exe --install-driver    # run the elevated driver installer and exit
TPU_Launcher.exe --setup             # first-run setup (unpack + download runtime), then start
```

Logs go to the in-window log panel and to `logs\tpu_launcher.log`.

## HTTP API (127.0.0.1 only)

| Method | Path | Request | Response |
|---|---|---|---|
| GET | `/status` | - | state, device (VID:PID, link speed), driver, runtime, models, `telemetry` |
| GET | `/models` | - | loaded models with tensor info |
| POST | `/models/load` | `{"path": "C:\\m\\x_edgetpu.tflite"}` or `{"model_b64": "...", "name": "..."}` or raw bytes (`application/octet-stream`, `?name=`) | `{"model_id", "model": {inputs, outputs, ...}}` |
| POST | `/models/{model_id}/infer` | `{"input_b64": "..."}`, `{"inputs": ["b64", ...]}` or raw bytes (single input) | `{"latency_ms", "total_ms", "outputs": [{index, name, dtype, shape, quantization, data_b64}]}` |
| POST | `/models/{model_id}/infer?format=raw&output=0` | same | raw output bytes + `X-Inference-Latency-Ms`, `X-Output-Shape`, `X-Output-Dtype` headers |
| POST | `/models/{model_id}/unload` | - | `{"unloaded": id}` (`DELETE /models/{id}` also works) |

Input tensors must be exactly `byte_size` bytes in the model's dtype and layout. For example,
a quantized MobileNet takes `uint8` NHWC `[1,224,224,3]` = 150528 bytes. Errors return
`{"error": "..."}` with status 400 (bad input), 404 (unknown model), 503 (TPU unavailable or
queue full) or 500.

All inferences go through one worker thread and a bounded queue (128), because the Edge TPU
runs one inference at a time. If the device is unplugged, models stay registered and
re-attach automatically when it comes back.

### Telemetry (`GET /status` → `telemetry`)

The accelerator reports no hardware counters over USB, so these are measured in software
around each `TfLiteInterpreterInvoke`:

```json
{
  "runtime_clock_mode": "standard",
  "usb_link_speed": "USB 3.0 SuperSpeed (5 Gbps)",
  "uptime_seconds": 512,
  "total_inferences": 1840,
  "rolling_window_seconds": 10,
  "estimated_utilization_pct": 23.4,
  "inferences_per_second": 87.1,
  "latency_ms": { "min": 2.61, "avg": 2.69, "max": 3.9, "last": 2.66 },
  "per_model": { "model-1": { "inferences_in_window": 871, "inferences_per_second": 87.1, "latency_ms": { ... } } }
}
```

`estimated_utilization_pct = (busy ms inside window / (window_s × 1000)) × 100`, clamped to 0..100.
An inference that straddles the window start only counts for the part inside the window.

## Test client

```powershell
python test_client.py --status-only
python test_client.py C:\models\mobilenet_v2_1.0_224_quant_edgetpu.tflite --runs 50
```

It uses only the standard library. It prints the device state, loads the model, sends
zeroed/random tensors, summarizes the outputs (dequantized top-5), prints the telemetry and
always unloads the model.

## How it works

* **USB** (`usb_monitor.rs`, `pnp.rs`): Windows' Plug and Play list (SetupAPI) is checked as
  well as libusb. A Coral with no driver (Device Manager code 28) is invisible to libusb, but
  Windows still lists it, so it's reported as *connected, driver missing* and the driver
  install is offered. libusb is polled every 750 ms, because libusb has no hotplug on
  Windows. `1a6e:089a` = bootloader/DFU, `18d1:9302` = runtime. Missing polls are debounced so
  the re-enumeration after the firmware upload isn't reported as an unplug. Link speed comes
  from `libusb_get_device_speed`. The driver probe opens the device with the WinUSB backend and
  then the UsbDk backend; `NOT_SUPPORTED` from both means the driver is missing. The probe is
  skipped while the runtime holds the device.
* **Runtime** (`tpu_bridge.rs`): loads `tensorflowlite_c.dll` (`tensorflow/lite/c/c_api.h`)
  and `edgetpu.dll` (`tflite/public/edgetpu_c.h`: `edgetpu_create_delegate`, `edgetpu_free_delegate`,
  `edgetpu_list_devices`, `edgetpu_version`). If those aren't exported, it falls back to the
  TF Lite external-delegate ABI (`tflite_plugin_create_delegate`), which is what Python's
  `load_delegate('edgetpu.dll')` uses. When a device appears, a keep-alive delegate is opened
  (`warm_up_on_connect`), which uploads the firmware, so the first inference is fast.
* **GUI** (`ui.rs`): egui over OpenGL (glow). There's no WebView. It reads `watch` channels
  and never blocks. If OpenGL is unavailable (e.g. some remote sessions), the app logs the
  error and keeps serving headless.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Red, "Setup required" | Click **Run setup**. As a developer: `build_tflite_c.cmd`, then rebuild |
| Setup: "cannot create …\\libs" | Move the folder somewhere writable (not Program Files) |
| Setup: download failed | Check the connection/proxy, or place `edgetpu_runtime_20221024.zip` in `downloads\` |
| "running scripts is disabled on this system" | Use the `.cmd` files, which bypass the policy for that one run |
| Red, "TfLiteInterpreterCreate failed" | Model not compiled with `edgetpu_compiler`, or the TF Lite version doesn't match (use 2.5.0) |
| Red, "Driver missing" / Device Manager code 28 | The app starts the install itself (one UAC prompt). Or click *Install USB driver*, or run `TPU_Launcher.exe --install-driver`. Set `auto_install_driver = false` to only use the button |
| Red, "could not open a USB Edge TPU" | Another process (e.g. a Python script) is using the TPU; close it |
| Yellow banner "USB 2.0 High-Speed" | Use a USB 3 port and the supplied USB 3 cable |
| "cannot bind 127.0.0.1:8765" | Another instance is running, or change `port` |
| Max clock mode | The device gets very hot under sustained load; `standard` is the default |

## Notes

- Coral and Edge TPU are trademarks of Google LLC. This project is not affiliated with Google.
- Google's Edge TPU runtime and driver package are downloaded from Google's official
  libedgetpu release at setup time and are not redistributed in this repository.
