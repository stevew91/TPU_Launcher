//! Local HTTP bridge (Axum), bound strictly to 127.0.0.1.
//!
//! | Method | Path                          | Body                                                     |
//! |--------|-------------------------------|----------------------------------------------------------|
//! | GET    | `/status`                     | -                                                        |
//! | GET    | `/models`                     | -                                                        |
//! | POST   | `/models/load`                | JSON `{"path": "..."}` or `{"model_b64": "...", "name": "..."}`, or raw bytes (`application/octet-stream`, optional `?name=`) |
//! | POST   | `/models/{model_id}/infer`    | JSON `{"input_b64": "..."}` / `{"inputs": ["b64", ...]}`, or raw bytes for a single input. `?format=raw` returns output 0 (or `&output=N`) as raw bytes |
//! | POST   | `/models/{model_id}/unload`   | -                                                        |
//! | DELETE | `/models/{model_id}`          | - (same as unload)                                       |
//!
//! Every request becomes a [`Command`] on the TPU worker's queue, so
//! inferences are serialized against the single Edge TPU.

use std::net::{Ipv4Addr, SocketAddr};
use std::path::PathBuf;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::oneshot;
use tracing::{error, info};

use crate::state::{run_state, Shared};
use crate::tpu_bridge::{BridgeError, Command, ModelSource};

const B64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({ "error": self.1 }))).into_response()
    }
}

impl From<BridgeError> for ApiError {
    fn from(e: BridgeError) -> Self {
        let code = match e {
            BridgeError::BadRequest(_) => StatusCode::BAD_REQUEST,
            BridgeError::NotFound(_) => StatusCode::NOT_FOUND,
            BridgeError::Unavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
            BridgeError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        ApiError(code, e.to_string())
    }
}

fn bad_request(msg: impl Into<String>) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, msg.into())
}

type ApiResult<T> = Result<T, ApiError>;

/// Submit a command and wait for the worker's reply.
async fn call<T>(shared: &Shared, make: impl FnOnce(oneshot::Sender<Result<T, BridgeError>>) -> Command) -> ApiResult<T> {
    let (tx, rx) = oneshot::channel();
    shared.bridge.submit(make(tx))?;
    rx.await
        .map_err(|_| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "TPU worker dropped the request".into()))?
        .map_err(ApiError::from)
}

fn is_json(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("application/json"))
}

fn decode_b64(s: &str, what: &str) -> ApiResult<Vec<u8>> {
    let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    B64.decode(clean.as_bytes())
        .map_err(|e| bad_request(format!("{what}: invalid base64 ({e})")))
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------

pub fn router(shared: Shared) -> Router {
    let limit = shared.cfg.max_body_mb * 1024 * 1024;
    Router::new()
        .route("/", get(index))
        .route("/status", get(status))
        .route("/models", get(list_models))
        .route("/models/load", post(load_model))
        .route("/models/{model_id}/infer", post(infer))
        .route("/models/{model_id}/unload", post(unload))
        .route("/models/{model_id}", delete(unload))
        .layer(DefaultBodyLimit::max(limit))
        .with_state(shared)
}

/// Bind to 127.0.0.1:<port> and serve until `shutdown` resolves.
/// Bind failures are reported in the GUI rather than crashing the app.
pub async fn serve(shared: Shared, shutdown: impl std::future::Future<Output = ()> + Send + 'static) {
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, shared.cfg.port));
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) => {
            let msg = format!("cannot bind {addr}: {e} (is another instance running? change `port` in config.toml)");
            error!("{msg}");
            shared.server.lock().error = Some(msg);
            return;
        }
    };
    let url = format!("http://{addr}");
    info!("Bridge server listening on {url}");
    {
        let mut s = shared.server.lock();
        s.address = Some(url);
        s.error = None;
    }
    let app = router(shared.clone());
    if let Err(e) = axum::serve(listener, app).with_graceful_shutdown(shutdown).await {
        error!("HTTP server error: {e}");
        shared.server.lock().error = Some(e.to_string());
    }
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

async fn index() -> Json<Value> {
    Json(json!({
        "name": "TPU Launcher",
        "version": env!("CARGO_PKG_VERSION"),
        "endpoints": [
            "GET /status", "GET /models", "POST /models/load",
            "POST /models/{model_id}/infer", "POST /models/{model_id}/unload"
        ]
    }))
}

/// Full status document. Also used by the GUI's "copy status JSON" button.
pub fn status_json(shared: &Shared) -> Value {
    let usb = shared.usb_rx.borrow().clone();
    let bridge = shared.bridge_rx.borrow().clone();
    let server = shared.server.lock().clone();
    let (state, reason) = run_state(
        &usb,
        &bridge,
        &shared.telemetry,
        shared.cfg.warm_up_on_connect,
        shared.setup.is_running(),
    );
    let telemetry = shared
        .telemetry
        .snapshot(bridge.clock_mode_str(), usb.link_speed_label());

    json!({
        "app": { "name": "TPU Launcher", "version": env!("CARGO_PKG_VERSION") },
        "state": state,
        "state_label": state.label(),
        "state_reason": reason,
        "busy": shared.telemetry.is_processing(std::time::Duration::ZERO),
        "device": {
            "connected": usb.phase != crate::usb_monitor::UsbPhase::Disconnected,
            "phase": usb.phase,
            "vid_pid": usb.vid_pid,
            "bus": usb.bus,
            "address": usb.address,
            "usb_link_speed": usb.link_speed_label(),
            "usb_link_bottleneck": usb.link_speed.is_bottleneck(),
            "re_enumerating": usb.re_enumerating,
            "error": usb.error,
        },
        "driver": usb.driver,
        "runtime": {
            "loaded": bridge.runtime_loaded,
            "error": bridge.runtime_error,
            "clock_mode": bridge.clock_mode_str(),
            "edgetpu_dll": bridge.edgetpu_dll,
            "edgetpu_version": bridge.edgetpu_version,
            "tflite_version": bridge.tflite_version,
            "tpu_open": bridge.tpu_open,
            "device_error": bridge.device_error,
        },
        "server": server,
        "setup": {
            "inventory": crate::setup::inventory(&shared.cfg),
            "progress": shared.setup.progress(),
        },
        "loaded_model_count": bridge.models.len(),
        "models": bridge.models,
        "telemetry": telemetry,
    })
}

async fn status(State(shared): State<Shared>) -> Json<Value> {
    Json(status_json(&shared))
}

async fn list_models(State(shared): State<Shared>) -> Json<Value> {
    let models = shared.bridge_rx.borrow().models.clone();
    Json(json!({ "models": models }))
}

#[derive(Deserialize)]
struct LoadJson {
    path: Option<PathBuf>,
    model_b64: Option<String>,
    name: Option<String>,
}

#[derive(Deserialize)]
struct NameQuery {
    name: Option<String>,
}

async fn load_model(
    State(shared): State<Shared>,
    Query(q): Query<NameQuery>,
    headers: HeaderMap,
    body: Bytes,
) -> ApiResult<Json<Value>> {
    let (name, source) = if is_json(&headers) {
        let req: LoadJson = serde_json::from_slice(&body).map_err(|e| bad_request(format!("invalid JSON: {e}")))?;
        let name = req.name.or(q.name);
        match (req.path, req.model_b64) {
            (Some(p), None) => (name, ModelSource::Path(p)),
            (None, Some(b)) => (name, ModelSource::Bytes(decode_b64(&b, "model_b64")?)),
            _ => return Err(bad_request("provide exactly one of \"path\" or \"model_b64\"")),
        }
    } else {
        if body.is_empty() {
            return Err(bad_request("empty body: send JSON {\"path\": ...} or the raw .tflite bytes"));
        }
        (q.name, ModelSource::Bytes(body.to_vec()))
    };

    let info = call(&shared, |reply| Command::Load { name, source, reply }).await?;
    Ok(Json(json!({
        "model_id": info.model_id,
        "model": info,
    })))
}

#[derive(Deserialize)]
struct InferJson {
    input_b64: Option<String>,
    inputs: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct InferQuery {
    /// "json" (default) or "raw".
    format: Option<String>,
    /// Output index returned when format=raw.
    output: Option<usize>,
}

async fn infer(
    State(shared): State<Shared>,
    Path(model_id): Path<String>,
    Query(q): Query<InferQuery>,
    headers: HeaderMap,
    body: Bytes,
) -> ApiResult<Response> {
    let inputs = if is_json(&headers) {
        let req: InferJson = serde_json::from_slice(&body).map_err(|e| bad_request(format!("invalid JSON: {e}")))?;
        match (req.inputs, req.input_b64) {
            (Some(list), None) => list
                .iter()
                .enumerate()
                .map(|(i, s)| decode_b64(s, &format!("inputs[{i}]")))
                .collect::<ApiResult<Vec<_>>>()?,
            (None, Some(one)) => vec![decode_b64(&one, "input_b64")?],
            _ => return Err(bad_request("provide exactly one of \"input_b64\" or \"inputs\"")),
        }
    } else {
        vec![body.to_vec()]
    };

    let r = call(&shared, |reply| Command::Infer { model_id, inputs, reply }).await?;

    if q.format.as_deref() == Some("raw") {
        let idx = q.output.unwrap_or(0);
        let out = r
            .outputs
            .get(idx)
            .ok_or_else(|| bad_request(format!("output index {idx} out of range ({} outputs)", r.outputs.len())))?;
        let mut resp = out.data.clone().into_response();
        let h = resp.headers_mut();
        h.insert(header::CONTENT_TYPE, HeaderValue::from_static("application/octet-stream"));
        let put = |h: &mut HeaderMap, k: &'static str, v: String| {
            if let Ok(v) = HeaderValue::from_str(&v) {
                h.insert(k, v);
            }
        };
        put(h, "x-inference-latency-ms", format!("{:.3}", r.latency_ms));
        put(h, "x-output-dtype", out.info.dtype.to_string());
        put(
            h,
            "x-output-shape",
            out.info.shape.iter().map(i32::to_string).collect::<Vec<_>>().join(","),
        );
        return Ok(resp);
    }

    let outputs: Vec<Value> = r
        .outputs
        .iter()
        .map(|o| {
            let mut v = serde_json::to_value(&o.info).unwrap_or(Value::Null);
            v["data_b64"] = Value::String(B64.encode(&o.data));
            v
        })
        .collect();
    Ok(Json(json!({
        "model_id": r.model_id,
        "latency_ms": (r.latency_ms * 1000.0).round() / 1000.0,
        "total_ms": (r.total_ms * 1000.0).round() / 1000.0,
        "outputs": outputs,
    }))
    .into_response())
}

async fn unload(State(shared): State<Shared>, Path(model_id): Path<String>) -> ApiResult<Json<Value>> {
    let info = call(&shared, |reply| Command::Unload { model_id, reply }).await?;
    Ok(Json(json!({ "unloaded": info.model_id, "name": info.name })))
}
