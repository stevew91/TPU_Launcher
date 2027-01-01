//! Edge TPU bridge: dynamic FFI bindings to the TensorFlow Lite C API and
//! libedgetpu, model management, and a single-threaded inference worker.
//!
//! # Native libraries (loaded at runtime with `libloading`, from `libs/`)
//!
//! | DLL                     | Header(s) the signatures come from                                  |
//! |-------------------------|---------------------------------------------------------------------|
//! | `tensorflowlite_c.dll`  | `tensorflow/lite/c/c_api.h`, `tensorflow/lite/c/c_api_types.h` (TF Lite C API) |
//! | `edgetpu.dll`           | `tflite/public/edgetpu_c.h` (libedgetpu) and the TF Lite *external delegate* plugin ABI (`tflite_plugin_create_delegate`) |
//! | `libusb-1.0.dll`        | not called directly; imported by `edgetpu.dll`                      |
//!
//! **ABI note:** `edgetpu.dll` hands back a `TfLiteDelegate*` whose struct
//! layout must match the TF Lite version inside `tensorflowlite_c.dll`.
//! The last libedgetpu release (runtime 2022-10-24 / v16) was built against
//! TensorFlow **2.5.0**, so build `tensorflowlite_c.dll` from the `v2.5.0` tag
//! (see README.md). A mismatched pair typically fails in
//! `TfLiteInterpreterCreate` or crashes in `Invoke`.
//!
//! # Threading
//!
//! TF Lite interpreters are not thread-safe and the Edge TPU executes one
//! inference at a time, so every native call happens on one dedicated OS
//! thread (`tpu-worker`). The HTTP API talks to it through a bounded command
//! queue and gets answers back on `tokio::sync::oneshot` channels. This both
//! serializes inferences and keeps raw pointers off other threads.

use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde::Serialize;
use tokio::sync::{oneshot, watch};
use tracing::{debug, error, info, warn};

use crate::config::ClockPref;
use crate::telemetry::Telemetry;
use crate::usb_monitor::{UsbPhase, UsbSnapshot};

// ---------------------------------------------------------------------------
// Raw FFI types
// ---------------------------------------------------------------------------

/// Raw C declarations. Opaque structs are zero-sized `#[repr(C)]` types that
/// are only ever used behind pointers.
#[allow(non_camel_case_types, dead_code)]
pub mod ffi {
    use super::*;

    // ---- tensorflow/lite/c/c_api_types.h -----------------------------------
    #[repr(C)]
    pub struct TfLiteModel {
        _p: [u8; 0],
    }
    #[repr(C)]
    pub struct TfLiteInterpreterOptions {
        _p: [u8; 0],
    }
    #[repr(C)]
    pub struct TfLiteInterpreter {
        _p: [u8; 0],
    }
    #[repr(C)]
    pub struct TfLiteTensor {
        _p: [u8; 0],
    }
    #[repr(C)]
    pub struct TfLiteDelegate {
        _p: [u8; 0],
    }

    /// `typedef enum TfLiteStatus { kTfLiteOk = 0, ... }`
    pub type TfLiteStatus = c_int;
    pub const K_TF_LITE_OK: TfLiteStatus = 0;

    /// `typedef enum TfLiteType` (c_api_types.h).
    pub type TfLiteType = c_int;

    /// `typedef struct TfLiteQuantizationParams { float scale; int32_t zero_point; }`
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct TfLiteQuantizationParams {
        pub scale: f32,
        pub zero_point: i32,
    }

    // ---- tensorflow/lite/c/c_api.h -----------------------------------------
    pub type TfLiteVersionFn = unsafe extern "C" fn() -> *const c_char;
    pub type TfLiteModelCreateFn =
        unsafe extern "C" fn(model_data: *const c_void, model_size: usize) -> *mut TfLiteModel;
    pub type TfLiteModelDeleteFn = unsafe extern "C" fn(model: *mut TfLiteModel);
    pub type TfLiteInterpreterOptionsCreateFn = unsafe extern "C" fn() -> *mut TfLiteInterpreterOptions;
    pub type TfLiteInterpreterOptionsDeleteFn = unsafe extern "C" fn(options: *mut TfLiteInterpreterOptions);
    pub type TfLiteInterpreterOptionsSetNumThreadsFn =
        unsafe extern "C" fn(options: *mut TfLiteInterpreterOptions, num_threads: i32);
    pub type TfLiteInterpreterOptionsAddDelegateFn =
        unsafe extern "C" fn(options: *mut TfLiteInterpreterOptions, delegate: *mut TfLiteDelegate);
    pub type TfLiteInterpreterCreateFn = unsafe extern "C" fn(
        model: *const TfLiteModel,
        optional_options: *const TfLiteInterpreterOptions,
    ) -> *mut TfLiteInterpreter;
    pub type TfLiteInterpreterDeleteFn = unsafe extern "C" fn(interpreter: *mut TfLiteInterpreter);
    pub type TfLiteInterpreterGetTensorCountFn = unsafe extern "C" fn(interpreter: *const TfLiteInterpreter) -> i32;
    pub type TfLiteInterpreterGetInputTensorFn =
        unsafe extern "C" fn(interpreter: *const TfLiteInterpreter, input_index: i32) -> *mut TfLiteTensor;
    pub type TfLiteInterpreterGetOutputTensorFn =
        unsafe extern "C" fn(interpreter: *const TfLiteInterpreter, output_index: i32) -> *const TfLiteTensor;
    pub type TfLiteInterpreterAllocateTensorsFn =
        unsafe extern "C" fn(interpreter: *mut TfLiteInterpreter) -> TfLiteStatus;
    pub type TfLiteInterpreterInvokeFn = unsafe extern "C" fn(interpreter: *mut TfLiteInterpreter) -> TfLiteStatus;
    pub type TfLiteTensorTypeFn = unsafe extern "C" fn(tensor: *const TfLiteTensor) -> TfLiteType;
    pub type TfLiteTensorNumDimsFn = unsafe extern "C" fn(tensor: *const TfLiteTensor) -> i32;
    pub type TfLiteTensorDimFn = unsafe extern "C" fn(tensor: *const TfLiteTensor, dim_index: i32) -> i32;
    pub type TfLiteTensorByteSizeFn = unsafe extern "C" fn(tensor: *const TfLiteTensor) -> usize;
    pub type TfLiteTensorNameFn = unsafe extern "C" fn(tensor: *const TfLiteTensor) -> *const c_char;
    pub type TfLiteTensorQuantizationParamsFn =
        unsafe extern "C" fn(tensor: *const TfLiteTensor) -> TfLiteQuantizationParams;
    pub type TfLiteTensorCopyFromBufferFn = unsafe extern "C" fn(
        tensor: *mut TfLiteTensor,
        input_data: *const c_void,
        input_data_size: usize,
    ) -> TfLiteStatus;
    pub type TfLiteTensorCopyToBufferFn = unsafe extern "C" fn(
        output_tensor: *const TfLiteTensor,
        output_data: *mut c_void,
        output_data_size: usize,
    ) -> TfLiteStatus;

    // ---- tflite/public/edgetpu_c.h (libedgetpu) -----------------------------
    /// `enum edgetpu_device_type { EDGETPU_APEX_PCI = 0, EDGETPU_APEX_USB = 1 }`
    pub type EdgeTpuDeviceType = c_int;
    pub const EDGETPU_APEX_PCI: EdgeTpuDeviceType = 0;
    pub const EDGETPU_APEX_USB: EdgeTpuDeviceType = 1;

    /// `struct edgetpu_device { enum edgetpu_device_type type; const char* path; }`
    #[repr(C)]
    pub struct EdgeTpuDevice {
        pub type_: EdgeTpuDeviceType,
        pub path: *const c_char,
    }

    /// `struct edgetpu_option { const char* name; const char* value; }`
    #[repr(C)]
    pub struct EdgeTpuOption {
        pub name: *const c_char,
        pub value: *const c_char,
    }

    /// `struct edgetpu_device* edgetpu_list_devices(size_t* num_devices);`
    pub type EdgeTpuListDevicesFn = unsafe extern "C" fn(num_devices: *mut usize) -> *mut EdgeTpuDevice;
    /// `void edgetpu_free_devices(struct edgetpu_device* dev);`
    pub type EdgeTpuFreeDevicesFn = unsafe extern "C" fn(dev: *mut EdgeTpuDevice);
    /// `TfLiteDelegate* edgetpu_create_delegate(enum edgetpu_device_type type,
    ///     const char* name, const struct edgetpu_option* options, size_t num_options);`
    pub type EdgeTpuCreateDelegateFn = unsafe extern "C" fn(
        type_: EdgeTpuDeviceType,
        name: *const c_char,
        options: *const EdgeTpuOption,
        num_options: usize,
    ) -> *mut TfLiteDelegate;
    /// `void edgetpu_free_delegate(TfLiteDelegate* delegate);`
    pub type EdgeTpuFreeDelegateFn = unsafe extern "C" fn(delegate: *mut TfLiteDelegate);
    /// `void edgetpu_verbosity(int verbosity);`
    pub type EdgeTpuVerbosityFn = unsafe extern "C" fn(verbosity: c_int);
    /// `const char* edgetpu_version();`
    pub type EdgeTpuVersionFn = unsafe extern "C" fn() -> *const c_char;

    // ---- TF Lite external-delegate plugin ABI (also exported by edgetpu.dll;
    //      this is what Python's `load_delegate('edgetpu.dll')` uses) --------
    /// `TfLiteDelegate* tflite_plugin_create_delegate(char** options_keys,
    ///     char** options_values, size_t num_options, void (*report_error)(const char*));`
    pub type PluginCreateDelegateFn = unsafe extern "C" fn(
        options_keys: *const *const c_char,
        options_values: *const *const c_char,
        num_options: usize,
        report_error: Option<unsafe extern "C" fn(*const c_char)>,
    ) -> *mut TfLiteDelegate;
    /// `void tflite_plugin_destroy_delegate(TfLiteDelegate* delegate);`
    pub type PluginDestroyDelegateFn = unsafe extern "C" fn(delegate: *mut TfLiteDelegate);
}

use ffi::*;

/// Resolve a symbol and copy the function pointer out of the `Symbol`.
/// The `Library` must outlive every use of the pointer (guaranteed by
/// keeping it in the same struct and dropping models first).
macro_rules! sym {
    ($lib:expr, $name:literal) => {{
        // SAFETY: the type comes from the field being assigned, which mirrors
        // the C header declaration noted next to each typedef above.
        let s = unsafe { $lib.get(concat!($name, "\0").as_bytes()) }
            .with_context(|| format!("symbol `{}` not exported", $name))?;
        *s
    }};
}

macro_rules! opt_sym {
    ($lib:expr, $name:literal) => {{
        // SAFETY: as in `sym!`.
        unsafe { $lib.get(concat!($name, "\0").as_bytes()) }.ok().map(|s| *s)
    }};
}

// ---------------------------------------------------------------------------
// Loaded libraries
// ---------------------------------------------------------------------------

/// Function table for `tensorflowlite_c.dll`.
struct TfLiteApi {
    version: TfLiteVersionFn,
    model_create: TfLiteModelCreateFn,
    model_delete: TfLiteModelDeleteFn,
    options_create: TfLiteInterpreterOptionsCreateFn,
    options_delete: TfLiteInterpreterOptionsDeleteFn,
    options_set_num_threads: TfLiteInterpreterOptionsSetNumThreadsFn,
    options_add_delegate: TfLiteInterpreterOptionsAddDelegateFn,
    interpreter_create: TfLiteInterpreterCreateFn,
    interpreter_delete: TfLiteInterpreterDeleteFn,
    get_input_count: TfLiteInterpreterGetTensorCountFn,
    get_output_count: TfLiteInterpreterGetTensorCountFn,
    get_input: TfLiteInterpreterGetInputTensorFn,
    get_output: TfLiteInterpreterGetOutputTensorFn,
    allocate_tensors: TfLiteInterpreterAllocateTensorsFn,
    invoke: TfLiteInterpreterInvokeFn,
    tensor_type: TfLiteTensorTypeFn,
    tensor_num_dims: TfLiteTensorNumDimsFn,
    tensor_dim: TfLiteTensorDimFn,
    tensor_byte_size: TfLiteTensorByteSizeFn,
    tensor_name: TfLiteTensorNameFn,
    tensor_quant: TfLiteTensorQuantizationParamsFn,
    copy_from_buffer: TfLiteTensorCopyFromBufferFn,
    copy_to_buffer: TfLiteTensorCopyToBufferFn,
    _lib: libloading::Library,
}

impl TfLiteApi {
    fn load(path: &Path) -> Result<Self> {
        let lib = load_library(path)?;
        Ok(Self {
            version: sym!(lib, "TfLiteVersion"),
            model_create: sym!(lib, "TfLiteModelCreate"),
            model_delete: sym!(lib, "TfLiteModelDelete"),
            options_create: sym!(lib, "TfLiteInterpreterOptionsCreate"),
            options_delete: sym!(lib, "TfLiteInterpreterOptionsDelete"),
            options_set_num_threads: sym!(lib, "TfLiteInterpreterOptionsSetNumThreads"),
            options_add_delegate: sym!(lib, "TfLiteInterpreterOptionsAddDelegate"),
            interpreter_create: sym!(lib, "TfLiteInterpreterCreate"),
            interpreter_delete: sym!(lib, "TfLiteInterpreterDelete"),
            get_input_count: sym!(lib, "TfLiteInterpreterGetInputTensorCount"),
            get_output_count: sym!(lib, "TfLiteInterpreterGetOutputTensorCount"),
            get_input: sym!(lib, "TfLiteInterpreterGetInputTensor"),
            get_output: sym!(lib, "TfLiteInterpreterGetOutputTensor"),
            allocate_tensors: sym!(lib, "TfLiteInterpreterAllocateTensors"),
            invoke: sym!(lib, "TfLiteInterpreterInvoke"),
            tensor_type: sym!(lib, "TfLiteTensorType"),
            tensor_num_dims: sym!(lib, "TfLiteTensorNumDims"),
            tensor_dim: sym!(lib, "TfLiteTensorDim"),
            tensor_byte_size: sym!(lib, "TfLiteTensorByteSize"),
            tensor_name: sym!(lib, "TfLiteTensorName"),
            tensor_quant: sym!(lib, "TfLiteTensorQuantizationParams"),
            copy_from_buffer: sym!(lib, "TfLiteTensorCopyFromBuffer"),
            copy_to_buffer: sym!(lib, "TfLiteTensorCopyToBuffer"),
            _lib: lib,
        })
    }
}

/// How a delegate is created / destroyed with the loaded `edgetpu.dll`.
#[derive(Clone, Copy)]
enum DelegateAbi {
    /// `edgetpu_create_delegate` / `edgetpu_free_delegate` (edgetpu_c.h).
    EdgeTpuC(EdgeTpuCreateDelegateFn, EdgeTpuFreeDelegateFn),
    /// `tflite_plugin_create_delegate` / `tflite_plugin_destroy_delegate`.
    Plugin(PluginCreateDelegateFn, PluginDestroyDelegateFn),
}

/// Function table for `edgetpu.dll`.
struct EdgeTpuApi {
    abi: DelegateAbi,
    list_devices: Option<EdgeTpuListDevicesFn>,
    free_devices: Option<EdgeTpuFreeDevicesFn>,
    version: Option<EdgeTpuVersionFn>,
    _lib: libloading::Library,
}

impl EdgeTpuApi {
    fn load(path: &Path) -> Result<Self> {
        let lib = load_library(path)?;
        let c_create: Option<EdgeTpuCreateDelegateFn> = opt_sym!(lib, "edgetpu_create_delegate");
        let c_free: Option<EdgeTpuFreeDelegateFn> = opt_sym!(lib, "edgetpu_free_delegate");
        let p_create: Option<PluginCreateDelegateFn> = opt_sym!(lib, "tflite_plugin_create_delegate");
        let p_free: Option<PluginDestroyDelegateFn> = opt_sym!(lib, "tflite_plugin_destroy_delegate");
        let abi = match (c_create, c_free, p_create, p_free) {
            (Some(c), Some(f), _, _) => DelegateAbi::EdgeTpuC(c, f),
            (_, _, Some(c), Some(f)) => DelegateAbi::Plugin(c, f),
            _ => bail!(
                "{} exports neither edgetpu_create_delegate nor tflite_plugin_create_delegate",
                path.display()
            ),
        };
        if let Some(verbosity) = opt_sym!(lib, "edgetpu_verbosity") {
            let verbosity: EdgeTpuVerbosityFn = verbosity;
            // SAFETY: plain setter, see edgetpu_c.h.
            unsafe { verbosity(0) };
        }
        Ok(Self {
            abi,
            list_devices: opt_sym!(lib, "edgetpu_list_devices"),
            free_devices: opt_sym!(lib, "edgetpu_free_devices"),
            version: opt_sym!(lib, "edgetpu_version"),
            _lib: lib,
        })
    }

    /// Number of USB Edge TPUs libedgetpu itself can see (None if unsupported).
    fn usb_device_count(&self) -> Option<usize> {
        let (list, free) = (self.list_devices?, self.free_devices?);
        let mut n = 0usize;
        // SAFETY: edgetpu_list_devices returns an array of `n` entries that
        // must be released with edgetpu_free_devices.
        unsafe {
            let devs = list(&mut n);
            if devs.is_null() {
                return Some(0);
            }
            let usb = std::slice::from_raw_parts(devs, n)
                .iter()
                .filter(|d| d.type_ == EDGETPU_APEX_USB)
                .count();
            free(devs);
            Some(usb)
        }
    }

    /// Create a delegate bound to the first USB Edge TPU (uploads firmware if
    /// the device is still in DFU mode - this can take a second or two).
    fn create_delegate(&self) -> Result<Delegate> {
        // SAFETY: arguments follow edgetpu_c.h / the plugin ABI; a NULL return
        // means "no device".
        let (ptr, free) = unsafe {
            match self.abi {
                DelegateAbi::EdgeTpuC(create, free) => {
                    (create(EDGETPU_APEX_USB, std::ptr::null(), std::ptr::null(), 0), DelegateFree::C(free))
                }
                DelegateAbi::Plugin(create, free) => {
                    let key = CString::new("device").unwrap();
                    let val = CString::new("usb").unwrap();
                    let keys = [key.as_ptr()];
                    let vals = [val.as_ptr()];
                    (create(keys.as_ptr(), vals.as_ptr(), 1, Some(report_error)), DelegateFree::Plugin(free))
                }
            }
        };
        if ptr.is_null() {
            bail!("edgetpu.dll could not open a USB Edge TPU (device missing, busy, or driver not installed)");
        }
        Ok(Delegate { ptr, free })
    }
}

unsafe extern "C" fn report_error(msg: *const c_char) {
    if !msg.is_null() {
        // SAFETY: libedgetpu passes a NUL-terminated string.
        let m = unsafe { CStr::from_ptr(msg) }.to_string_lossy();
        error!("edgetpu: {m}");
    }
}

#[derive(Clone, Copy)]
enum DelegateFree {
    C(EdgeTpuFreeDelegateFn),
    Plugin(PluginDestroyDelegateFn),
}

/// Owned `TfLiteDelegate*`. Freed on drop.
struct Delegate {
    ptr: *mut TfLiteDelegate,
    free: DelegateFree,
}

impl Drop for Delegate {
    fn drop(&mut self) {
        // SAFETY: ptr came from the matching create function and is freed once.
        unsafe {
            match self.free {
                DelegateFree::C(f) => f(self.ptr),
                DelegateFree::Plugin(f) => f(self.ptr),
            }
        }
    }
}

/// Load a DLL. On Windows use LOAD_WITH_ALTERED_SEARCH_PATH so the DLL's own
/// folder is searched for its dependencies (e.g. libusb-1.0.dll next to
/// edgetpu.dll); the `libs/` folder set via SetDllDirectoryW is searched too.
fn load_library(path: &Path) -> Result<libloading::Library> {
    #[cfg(windows)]
    {
        const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;
        // SAFETY: loading a vendor DLL runs its DllMain; these are trusted
        // bundled libraries.
        let lib = unsafe { libloading::os::windows::Library::load_with_flags(path, LOAD_WITH_ALTERED_SEARCH_PATH) }
            .with_context(|| format!("loading {}", path.display()))?;
        Ok(lib.into())
    }
    #[cfg(not(windows))]
    {
        // SAFETY: as above.
        unsafe { libloading::Library::new(path) }.with_context(|| format!("loading {}", path.display()))
    }
}

/// The edgetpu.dll variant that was actually loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ClockMode {
    Standard,
    Max,
    Unknown,
}

impl ClockMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Max => "max",
            Self::Unknown => "unknown",
        }
    }
}

fn platform_dll(stem: &str) -> String {
    if cfg!(windows) {
        format!("{stem}.dll")
    } else if cfg!(target_os = "macos") {
        format!("lib{stem}.dylib")
    } else {
        format!("lib{stem}.so")
    }
}

/// Pick the edgetpu library according to the configured clock preference.
fn find_edgetpu(libs: &Path, pref: ClockPref) -> Option<(PathBuf, ClockMode)> {
    let name = if cfg!(windows) { "edgetpu.dll".to_string() } else { platform_dll("edgetpu") };
    let std_p = (libs.join("standard").join(&name), ClockMode::Standard);
    let max_p = (libs.join("max").join(&name), ClockMode::Max);
    let flat = (libs.join(&name), ClockMode::Unknown);
    let order = match pref {
        ClockPref::Max => vec![max_p, std_p, flat],
        ClockPref::Standard | ClockPref::Auto => vec![std_p, max_p, flat],
    };
    order.into_iter().find(|(p, _)| p.exists())
}

/// Both native libraries, loaded.
struct Runtime {
    tfl: TfLiteApi,
    etpu: EdgeTpuApi,
}

// ---------------------------------------------------------------------------
// Tensors & models
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct Quantization {
    pub scale: f32,
    pub zero_point: i32,
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorInfo {
    pub index: usize,
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<i32>,
    pub byte_size: usize,
    pub quantization: Quantization,
}

fn dtype_name(t: TfLiteType) -> &'static str {
    // Values from `typedef enum TfLiteType` in c_api_types.h.
    match t {
        0 => "notype",
        1 => "float32",
        2 => "int32",
        3 => "uint8",
        4 => "int64",
        5 => "string",
        6 => "bool",
        7 => "int16",
        8 => "complex64",
        9 => "int8",
        10 => "float16",
        11 => "float64",
        12 => "complex128",
        13 => "uint64",
        14 => "resource",
        15 => "variant",
        16 => "uint32",
        _ => "unknown",
    }
}

/// A live interpreter bound to an Edge TPU delegate.
struct Instance {
    interp: *mut TfLiteInterpreter,
    model: *mut TfLiteModel,
    interpreter_delete: TfLiteInterpreterDeleteFn,
    model_delete: TfLiteModelDeleteFn,
    // Dropped after `Drop::drop` runs, i.e. after the interpreter is gone.
    _delegate: Delegate,
}

impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: created by TfLiteInterpreterCreate / TfLiteModelCreate; the
        // interpreter must go before its delegate (dropped right after this).
        unsafe {
            (self.interpreter_delete)(self.interp);
            (self.model_delete)(self.model);
        }
    }
}

struct LoadedModel {
    id: String,
    name: String,
    source: String,
    inputs: Vec<TensorInfo>,
    outputs: Vec<TensorInfo>,
    inference_count: u64,
    loaded_at: chrono::DateTime<chrono::Local>,
    /// `None` while the device is gone; rebuilt on reconnect.
    /// Declared before `bytes`: TfLiteModelCreate does not copy the buffer,
    /// so the instance must be dropped first.
    instance: Option<Instance>,
    bytes: Vec<u8>,
}

/// Public description of a model (API + UI).
#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub model_id: String,
    pub name: String,
    pub source: String,
    pub size_bytes: usize,
    pub attached: bool,
    pub inference_count: u64,
    pub loaded_at: String,
    pub inputs: Vec<TensorInfo>,
    pub outputs: Vec<TensorInfo>,
}

impl LoadedModel {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            model_id: self.id.clone(),
            name: self.name.clone(),
            source: self.source.clone(),
            size_bytes: self.bytes.len(),
            attached: self.instance.is_some(),
            inference_count: self.inference_count,
            loaded_at: self.loaded_at.to_rfc3339(),
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
        }
    }
}

impl Runtime {
    fn tensor_info(&self, t: *const TfLiteTensor, index: usize) -> TensorInfo {
        let api = &self.tfl;
        // SAFETY: `t` is a valid tensor owned by a live interpreter.
        unsafe {
            let dims = (api.tensor_num_dims)(t).max(0);
            let name_ptr = (api.tensor_name)(t);
            let q = (api.tensor_quant)(t);
            TensorInfo {
                index,
                name: if name_ptr.is_null() {
                    String::new()
                } else {
                    CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
                },
                dtype: dtype_name((api.tensor_type)(t)),
                shape: (0..dims).map(|i| (api.tensor_dim)(t, i)).collect(),
                byte_size: (api.tensor_byte_size)(t),
                quantization: Quantization {
                    scale: q.scale,
                    zero_point: q.zero_point,
                },
            }
        }
    }

    /// Build an interpreter for `bytes` with a fresh Edge TPU delegate.
    /// Returns the instance plus input/output tensor descriptions.
    fn instantiate(&self, bytes: &[u8]) -> Result<(Instance, Vec<TensorInfo>, Vec<TensorInfo>)> {
        let api = &self.tfl;
        let delegate = self.etpu.create_delegate()?;
        // SAFETY: standard TF Lite C API sequence (c_api.h). Every pointer is
        // checked for NULL; ownership is transferred into `Instance`.
        unsafe {
            let model = (api.model_create)(bytes.as_ptr().cast(), bytes.len());
            if model.is_null() {
                bail!("TfLiteModelCreate failed - not a valid .tflite flatbuffer");
            }
            let opts = (api.options_create)();
            (api.options_set_num_threads)(opts, 1);
            (api.options_add_delegate)(opts, delegate.ptr);
            let interp = (api.interpreter_create)(model, opts);
            (api.options_delete)(opts); // the interpreter keeps its own copy
            if interp.is_null() {
                (api.model_delete)(model);
                bail!(
                    "TfLiteInterpreterCreate failed - is the model compiled with edgetpu_compiler, \
                     and does tensorflowlite_c.dll match the TF version edgetpu.dll was built for (2.5.0)?"
                );
            }
            let inst = Instance {
                interp,
                model,
                interpreter_delete: api.interpreter_delete,
                model_delete: api.model_delete,
                _delegate: delegate,
            };
            if (api.allocate_tensors)(interp) != K_TF_LITE_OK {
                bail!("TfLiteInterpreterAllocateTensors failed");
            }
            let n_in = (api.get_input_count)(interp).max(0) as usize;
            let n_out = (api.get_output_count)(interp).max(0) as usize;
            let inputs = (0..n_in)
                .map(|i| self.tensor_info((api.get_input)(interp, i as i32), i))
                .collect();
            let outputs = (0..n_out)
                .map(|i| self.tensor_info((api.get_output)(interp, i as i32), i))
                .collect();
            Ok((inst, inputs, outputs))
        }
    }
}

// ---------------------------------------------------------------------------
// Commands, errors and published state
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum BridgeError {
    BadRequest(String),
    NotFound(String),
    /// TPU/runtime not available right now (HTTP 503).
    Unavailable(String),
    Internal(String),
}

impl std::fmt::Display for BridgeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadRequest(m) | Self::NotFound(m) | Self::Unavailable(m) | Self::Internal(m) => f.write_str(m),
        }
    }
}

pub type Reply<T> = oneshot::Sender<std::result::Result<T, BridgeError>>;

pub enum ModelSource {
    Path(PathBuf),
    Bytes(Vec<u8>),
}

#[derive(Debug, Clone, Serialize)]
pub struct OutputTensor {
    #[serde(flatten)]
    pub info: TensorInfo,
    #[serde(skip)]
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct InferResult {
    pub model_id: String,
    /// Time spent in `TfLiteInterpreterInvoke` (the TPU round trip).
    pub latency_ms: f64,
    /// Copy-in + invoke + copy-out.
    pub total_ms: f64,
    pub outputs: Vec<OutputTensor>,
}

pub enum Command {
    Load {
        name: Option<String>,
        source: ModelSource,
        reply: Reply<ModelInfo>,
    },
    Infer {
        model_id: String,
        inputs: Vec<Vec<u8>>,
        reply: Reply<InferResult>,
    },
    Unload {
        model_id: String,
        reply: Reply<ModelInfo>,
    },
    Usb(UsbSnapshot),
    /// First-run setup placed the DLLs: try loading the runtime again.
    ReloadRuntime,
    Shutdown,
}

/// State published by the worker for the API and GUI.
#[derive(Debug, Clone, Serialize, Default)]
pub struct BridgeSnapshot {
    pub runtime_loaded: bool,
    pub runtime_error: Option<String>,
    pub clock_mode: Option<ClockMode>,
    pub edgetpu_dll: Option<String>,
    pub edgetpu_version: Option<String>,
    pub tflite_version: Option<String>,
    /// The bridge currently holds the TPU open (firmware loaded).
    pub tpu_open: bool,
    /// Latest device-level fault (delegate creation / invoke failure).
    pub device_error: Option<String>,
    pub models: Vec<ModelInfo>,
}

impl BridgeSnapshot {
    pub fn clock_mode_str(&self) -> &'static str {
        self.clock_mode.map_or("unknown", ClockMode::as_str)
    }
}

/// Cloneable handle used by the API to submit work.
#[derive(Clone)]
pub struct BridgeHandle {
    tx: SyncSender<Command>,
}

const QUEUE_DEPTH: usize = 128;

impl BridgeHandle {
    /// Submit a command without blocking the async runtime.
    pub fn submit(&self, cmd: Command) -> std::result::Result<(), BridgeError> {
        self.tx.try_send(cmd).map_err(|e| match e {
            TrySendError::Full(_) => BridgeError::Unavailable("inference queue is full, retry later".into()),
            TrySendError::Disconnected(_) => BridgeError::Unavailable("TPU worker has stopped".into()),
        })
    }

    /// Blocking send for internal control messages (USB updates, shutdown).
    pub fn send(&self, cmd: Command) {
        let _ = self.tx.send(cmd);
    }
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

pub struct WorkerConfig {
    pub libs_dir: PathBuf,
    pub clock_pref: ClockPref,
    pub warm_up_on_connect: bool,
}

/// Start the TPU worker thread.
pub fn spawn(
    cfg: WorkerConfig,
    telemetry: Arc<Telemetry>,
    claimed: Arc<AtomicBool>,
    snapshot_tx: watch::Sender<BridgeSnapshot>,
) -> std::io::Result<(BridgeHandle, std::thread::JoinHandle<()>)> {
    let (tx, rx) = std::sync::mpsc::sync_channel(QUEUE_DEPTH);
    let join = std::thread::Builder::new()
        .name("tpu-worker".into())
        .spawn(move || {
            let mut w = Worker::new(cfg, telemetry, claimed, snapshot_tx);
            w.run(rx);
        })?;
    Ok((BridgeHandle { tx }, join))
}

struct Worker {
    // Field order matters for drop: models (interpreters + delegates) and the
    // keep-alive delegate go before the libraries they point into.
    models: BTreeMap<String, LoadedModel>,
    keepalive: Option<Delegate>,
    runtime: Option<Runtime>,

    cfg: WorkerConfig,
    telemetry: Arc<Telemetry>,
    claimed: Arc<AtomicBool>,
    snap_tx: watch::Sender<BridgeSnapshot>,
    snap: BridgeSnapshot,
    usb: UsbSnapshot,
    next_model_no: u64,
    /// Back-off for warm-up retries after a failure.
    next_open_attempt: Instant,
}

impl Worker {
    fn new(
        cfg: WorkerConfig,
        telemetry: Arc<Telemetry>,
        claimed: Arc<AtomicBool>,
        snap_tx: watch::Sender<BridgeSnapshot>,
    ) -> Self {
        let mut w = Self {
            models: BTreeMap::new(),
            keepalive: None,
            runtime: None,
            cfg,
            telemetry,
            claimed,
            snap_tx,
            snap: BridgeSnapshot::default(),
            usb: UsbSnapshot::default(),
            next_model_no: 1,
            next_open_attempt: Instant::now(),
        };
        w.load_runtime();
        w.publish();
        w
    }

    fn load_runtime(&mut self) {
        let libs = self.cfg.libs_dir.clone();
        let tfl_path = libs.join(platform_dll("tensorflowlite_c"));
        let result = (|| -> Result<(Runtime, PathBuf, ClockMode)> {
            if !tfl_path.exists() {
                bail!("{} not found", tfl_path.display());
            }
            let (etpu_path, mode) = find_edgetpu(&libs, self.cfg.clock_pref).ok_or_else(|| {
                anyhow!(
                    "edgetpu.dll not found in {0}\\standard, {0}\\max or {0}",
                    libs.display()
                )
            })?;
            // Load TF Lite first, then the delegate library.
            let tfl = TfLiteApi::load(&tfl_path)?;
            let etpu = EdgeTpuApi::load(&etpu_path)?;
            Ok((Runtime { tfl, etpu }, etpu_path, mode))
        })();

        match result {
            Ok((rt, etpu_path, mode)) => {
                // SAFETY: version functions return static NUL-terminated strings.
                let tfl_v = unsafe { CStr::from_ptr((rt.tfl.version)()) }.to_string_lossy().into_owned();
                let etpu_v = rt
                    .etpu
                    .version
                    .map(|f| unsafe { CStr::from_ptr(f()) }.to_string_lossy().into_owned());
                info!(
                    "Edge TPU runtime loaded: {} (clock mode {}), TF Lite {}",
                    etpu_path.display(),
                    mode.as_str(),
                    tfl_v
                );
                if let Some(v) = &etpu_v {
                    info!("libedgetpu version: {v}");
                }
                if mode == ClockMode::Max {
                    warn!("Maximum clock mode: the accelerator can become very hot during sustained use");
                }
                self.snap.runtime_loaded = true;
                self.snap.runtime_error = None;
                self.snap.clock_mode = Some(mode);
                self.snap.edgetpu_dll = Some(etpu_path.display().to_string());
                self.snap.edgetpu_version = etpu_v;
                self.snap.tflite_version = Some(tfl_v);
                self.runtime = Some(rt);
            }
            Err(e) => {
                let msg = format!("{e:#}");
                // Expected before first-run setup, so a warning rather than an error.
                warn!("Edge TPU runtime not available: {msg}");
                self.snap.runtime_loaded = false;
                self.snap.runtime_error = Some(msg);
                self.snap.clock_mode = Some(ClockMode::Unknown);
            }
        }
    }

    fn publish(&mut self) {
        self.snap.tpu_open = self.keepalive.is_some() || self.models.values().any(|m| m.instance.is_some());
        self.snap.models = self.models.values().map(LoadedModel::info).collect();
        self.claimed.store(self.snap.tpu_open, Ordering::Release);
        self.snap_tx.send_replace(self.snap.clone());
    }

    fn run(&mut self, rx: Receiver<Command>) {
        info!("TPU worker started");
        loop {
            match rx.recv_timeout(Duration::from_secs(1)) {
                Ok(Command::Shutdown) | Err(RecvTimeoutError::Disconnected) => break,
                Ok(cmd) => self.handle(cmd),
                Err(RecvTimeoutError::Timeout) => {}
            }
            // Periodic: retry opening the TPU after a failure.
            self.maybe_open_device();
        }
        info!("TPU worker shutting down; releasing TPU");
        self.release_device();
        self.models.clear();
    }

    fn handle(&mut self, cmd: Command) {
        match cmd {
            Command::Usb(s) => self.on_usb(s),
            Command::Load { name, source, reply } => {
                let r = self.load_model(name, source);
                let _ = reply.send(r);
                self.publish();
            }
            Command::Infer { model_id, inputs, reply } => {
                let r = self.infer(&model_id, inputs);
                let _ = reply.send(r);
            }
            Command::Unload { model_id, reply } => {
                let r = match self.models.remove(&model_id) {
                    Some(m) => {
                        info!("Unloaded model {} ({})", m.id, m.name);
                        Ok(m.info())
                    }
                    None => Err(BridgeError::NotFound(format!("unknown model_id '{model_id}'"))),
                };
                let _ = reply.send(r);
                self.publish();
            }
            Command::ReloadRuntime => {
                if self.runtime.is_none() {
                    self.load_runtime();
                    self.next_open_attempt = Instant::now();
                    self.publish();
                    self.maybe_open_device();
                }
            }
            Command::Shutdown => {}
        }
    }

    fn on_usb(&mut self, s: UsbSnapshot) {
        let prev = std::mem::replace(&mut self.usb, s);
        let gone = self.usb.phase == UsbPhase::Disconnected;
        let new_generation = self.usb.generation != prev.generation;

        if gone || (new_generation && prev.phase != UsbPhase::Disconnected) {
            if self.snap.tpu_open {
                warn!("Coral session ended - releasing TPU handles (models stay registered and re-attach on reconnect)");
            }
            self.release_device();
            self.snap.device_error = None;
            self.publish();
        }
        if !gone {
            if new_generation {
                self.next_open_attempt = Instant::now(); // fresh device: try right away
            }
            self.maybe_open_device();
        }
    }

    /// Drop every interpreter and delegate (device unplugged / shutting down).
    fn release_device(&mut self) {
        for m in self.models.values_mut() {
            m.instance = None;
        }
        self.keepalive = None;
        self.telemetry.session_ended();
        self.claimed.store(false, Ordering::Release);
    }

    /// Open the TPU (firmware upload + keep-alive) and re-attach models,
    /// if a device is present and we are not already holding it.
    fn maybe_open_device(&mut self) {
        let present = self.usb.phase != UsbPhase::Disconnected;
        let detached = self.models.values().any(|m| m.instance.is_none());
        let want = present
            && self.runtime.is_some()
            && !self.usb.driver.is_missing()
            && ((self.cfg.warm_up_on_connect && self.keepalive.is_none()) || detached);
        if !want || Instant::now() < self.next_open_attempt {
            return;
        }

        // Tell the USB monitor not to probe the device while libedgetpu opens
        // it (and re-enumerates it from DFU to runtime mode).
        self.claimed.store(true, Ordering::Release);
        let rt = self.runtime.as_ref().expect("checked above");

        if self.cfg.warm_up_on_connect && self.keepalive.is_none() {
            if self.usb.phase == UsbPhase::Bootloader {
                info!("Uploading Edge TPU firmware (device in DFU mode)...");
            }
            let t0 = Instant::now();
            match rt.etpu.create_delegate() {
                Ok(d) => {
                    info!(
                        "Edge TPU opened and initialized in {:.0} ms",
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                    if let Some(n) = rt.etpu.usb_device_count() {
                        debug!("libedgetpu sees {n} USB Edge TPU(s)");
                    }
                    self.keepalive = Some(d);
                    self.snap.device_error = None;
                    self.telemetry.session_started();
                }
                Err(e) => {
                    self.fail_open(format!("{e:#}"));
                    return;
                }
            }
        }

        // Re-attach models that lost their interpreter on disconnect.
        let mut reattach_err = None;
        for m in self.models.values_mut().filter(|m| m.instance.is_none()) {
            match rt.instantiate(&m.bytes) {
                Ok((inst, _, _)) => {
                    info!("Re-attached model {} ({}) to the TPU", m.id, m.name);
                    m.instance = Some(inst);
                    self.telemetry.session_started();
                }
                Err(e) => {
                    reattach_err = Some(format!("re-attaching {}: {e:#}", m.id));
                    break;
                }
            }
        }
        if let Some(e) = reattach_err {
            self.fail_open(e);
            return;
        }
        self.publish();
    }

    fn fail_open(&mut self, msg: String) {
        error!("Could not open Edge TPU: {msg}");
        self.snap.device_error = Some(msg);
        self.next_open_attempt = Instant::now() + Duration::from_secs(5);
        self.publish(); // also resets `claimed` to the real state
    }

    fn load_model(&mut self, name: Option<String>, source: ModelSource) -> std::result::Result<ModelInfo, BridgeError> {
        let Some(rt) = self.runtime.as_ref() else {
            return Err(BridgeError::Unavailable(format!(
                "Edge TPU runtime not loaded: {}",
                self.snap.runtime_error.clone().unwrap_or_default()
            )));
        };
        if self.usb.phase == UsbPhase::Disconnected {
            return Err(BridgeError::Unavailable("Coral USB Accelerator not connected".into()));
        }

        let (bytes, source_label, default_name) = match source {
            ModelSource::Path(p) => {
                let bytes = std::fs::read(&p)
                    .map_err(|e| BridgeError::BadRequest(format!("cannot read {}: {e}", p.display())))?;
                let n = p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                (bytes, p.display().to_string(), n)
            }
            ModelSource::Bytes(b) => (b, "upload".to_string(), "uploaded_model.tflite".to_string()),
        };
        if bytes.len() < 8 || &bytes[4..8] != b"TFL3" {
            return Err(BridgeError::BadRequest("not a TensorFlow Lite flatbuffer (missing TFL3 identifier)".into()));
        }
        let name = name.unwrap_or(default_name);
        if !name.contains("_edgetpu") {
            warn!("Model '{name}' does not look edgetpu-compiled; unsupported ops will run on the CPU");
        }

        self.claimed.store(true, Ordering::Release);
        let t0 = Instant::now();
        let (inst, inputs, outputs) = match rt.instantiate(&bytes) {
            Ok(v) => v,
            Err(e) => {
                let msg = format!("{e:#}");
                error!("Model load failed: {msg}");
                // `handle` publishes afterwards, which also resets `claimed`.
                return Err(if msg.contains("could not open a USB Edge TPU") {
                    self.snap.device_error = Some(msg.clone());
                    BridgeError::Unavailable(msg)
                } else {
                    BridgeError::BadRequest(msg)
                });
            }
        };
        self.telemetry.session_started();

        let id = format!("model-{}", self.next_model_no);
        self.next_model_no += 1;
        info!(
            "Loaded model {id} '{name}' ({} KiB, {} in / {} out) in {:.0} ms",
            bytes.len() / 1024,
            inputs.len(),
            outputs.len(),
            t0.elapsed().as_secs_f64() * 1000.0
        );
        let m = LoadedModel {
            id: id.clone(),
            name,
            source: source_label,
            inputs,
            outputs,
            inference_count: 0,
            loaded_at: chrono::Local::now(),
            instance: Some(inst),
            bytes,
        };
        let info = m.info();
        self.models.insert(id, m);
        Ok(info)
    }

    fn infer(&mut self, model_id: &str, inputs: Vec<Vec<u8>>) -> std::result::Result<InferResult, BridgeError> {
        let rt = self
            .runtime
            .as_ref()
            .ok_or_else(|| BridgeError::Unavailable("Edge TPU runtime not loaded".into()))?;
        let m = self
            .models
            .get_mut(model_id)
            .ok_or_else(|| BridgeError::NotFound(format!("unknown model_id '{model_id}'")))?;
        let inst = m.instance.as_ref().ok_or_else(|| {
            BridgeError::Unavailable("TPU not connected - model will re-attach automatically when it is".into())
        })?;

        if inputs.len() != m.inputs.len() {
            return Err(BridgeError::BadRequest(format!(
                "model expects {} input tensor(s), got {}",
                m.inputs.len(),
                inputs.len()
            )));
        }
        for (i, (data, info)) in inputs.iter().zip(&m.inputs).enumerate() {
            if data.len() != info.byte_size {
                return Err(BridgeError::BadRequest(format!(
                    "input {i} ('{}', {} {:?}) needs exactly {} bytes, got {}",
                    info.name,
                    info.dtype,
                    info.shape,
                    info.byte_size,
                    data.len()
                )));
            }
        }

        let api = &rt.tfl;
        let t_total = Instant::now();
        self.telemetry.begin_inference();
        // SAFETY: interpreter is alive; buffer sizes were validated above and
        // equal TfLiteTensorByteSize.
        let invoke_result = unsafe {
            for (i, data) in inputs.iter().enumerate() {
                let t = (api.get_input)(inst.interp, i as i32);
                if (api.copy_from_buffer)(t, data.as_ptr().cast(), data.len()) != K_TF_LITE_OK {
                    self.telemetry.abort_inference();
                    return Err(BridgeError::Internal(format!("TfLiteTensorCopyFromBuffer failed for input {i}")));
                }
            }
            let t_invoke = Instant::now();
            let status = (api.invoke)(inst.interp);
            (status, t_invoke.elapsed())
        };
        let (status, invoke_time) = invoke_result;
        if status != K_TF_LITE_OK {
            self.telemetry.abort_inference();
            let msg = "TfLiteInterpreterInvoke failed (USB error or device lost?)".to_string();
            error!("{msg} [model {model_id}]");
            self.snap.device_error = Some(msg.clone());
            self.snap_tx.send_replace(self.snap.clone());
            return Err(BridgeError::Unavailable(msg));
        }
        let latency_ms = invoke_time.as_secs_f64() * 1000.0;
        self.telemetry.record(model_id, latency_ms);

        let mut outputs = Vec::with_capacity(m.outputs.len());
        for info in &m.outputs {
            let mut buf = vec![0u8; info.byte_size];
            // SAFETY: buffer has exactly byte_size bytes.
            let ok = unsafe {
                let t = (api.get_output)(inst.interp, info.index as i32);
                (api.copy_to_buffer)(t, buf.as_mut_ptr().cast(), buf.len())
            };
            if ok != K_TF_LITE_OK {
                return Err(BridgeError::Internal(format!("TfLiteTensorCopyToBuffer failed for output {}", info.index)));
            }
            outputs.push(OutputTensor {
                info: info.clone(),
                data: buf,
            });
        }
        m.inference_count += 1;
        if self.snap.device_error.is_some() {
            self.snap.device_error = None; // a successful inference clears a stale fault
            self.publish();
        }
        Ok(InferResult {
            model_id: model_id.to_string(),
            latency_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
            outputs,
        })
    }
}
