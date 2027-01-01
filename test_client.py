#!/usr/bin/env python3
"""TPU Launcher end-to-end test client.

Uses only the Python standard library - no pycoral, tflite_runtime or numpy.

    python test_client.py path\\to\\model_edgetpu.tflite
    python test_client.py model_edgetpu.tflite --runs 50 --input random
    python test_client.py --status-only

Steps:
  1. GET  /status                      -> device state, VID:PID, USB link, clock mode
  2. POST /models/load                 -> model_id + tensor descriptions
  3. POST /models/{id}/infer (xN)      -> output shapes / summary + latency
  4. GET  /status                      -> updated telemetry
  5. POST /models/{id}/unload          (always, even after an error)
"""

import argparse
import array
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request

# dtype name (as reported by the bridge) -> (array typecode, item size)
DTYPES = {
    "uint8": ("B", 1),
    "int8": ("b", 1),
    "int16": ("h", 2),
    "int32": ("i", 4),
    "int64": ("q", 8),
    "float32": ("f", 4),
    "float64": ("d", 8),
}


class BridgeError(Exception):
    pass


class Bridge:
    def __init__(self, base_url, timeout=60.0):
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method, path, payload=None):
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            try:
                msg = json.loads(body).get("error", body)
            except ValueError:
                msg = body
            raise BridgeError("{} {} -> HTTP {}: {}".format(method, path, e.code, msg)) from None
        except urllib.error.URLError as e:
            raise BridgeError(
                "cannot reach TPU Launcher at {} ({}). Is TPU_Launcher.exe running?".format(self.base, e.reason)
            ) from None

    def status(self):
        return self._request("GET", "/status")

    def load(self, path):
        return self._request("POST", "/models/load", {"path": os.path.abspath(path)})

    def infer(self, model_id, inputs):
        payload = {"inputs": [base64.b64encode(b).decode("ascii") for b in inputs]}
        return self._request("POST", "/models/{}/infer".format(model_id), payload)

    def unload(self, model_id):
        return self._request("POST", "/models/{}/unload".format(model_id))


def fmt_ms(v):
    return "-" if v is None else "{:.2f}".format(v)


def print_device(status):
    dev = status["device"]
    rt = status["runtime"]
    print("  State        : {} ({})".format(status["state_label"], status["state_reason"]))
    print("  VID:PID      : {}".format(dev["vid_pid"] or "Not detected"))
    print("  USB link     : {}".format(dev["usb_link_speed"]))
    print("  Clock mode   : {}".format(rt["clock_mode"]))
    print("  Driver       : {}".format(status["driver"].get("status")))
    print("  Runtime      : {}".format("loaded" if rt["loaded"] else "NOT loaded - {}".format(rt["error"])))


def print_telemetry(status):
    t = status["telemetry"]
    lat = t["latency_ms"]
    print("  estimated_utilization_pct : {:.2f} %".format(t["estimated_utilization_pct"]))
    print("  inferences_per_second     : {:.2f} (over {} s)".format(t["inferences_per_second"], t["rolling_window_seconds"]))
    print("  latency_ms min/avg/max/last : {} / {} / {} / {}".format(
        fmt_ms(lat["min"]), fmt_ms(lat["avg"]), fmt_ms(lat["max"]), fmt_ms(lat["last"])))
    print("  total_inferences          : {}".format(t["total_inferences"]))
    print("  uptime_seconds            : {}".format(t["uptime_seconds"]))


def make_input(tensor, mode):
    n = tensor["byte_size"]
    if mode == "random":
        return os.urandom(n)
    return bytes(n)


def summarize_output(out):
    raw = base64.b64decode(out["data_b64"])
    dtype = out["dtype"]
    line = "  [{}] {:<28} {:<8} shape={} ({} bytes)".format(
        out["index"], (out["name"] or "")[:28], dtype, out["shape"], len(raw))
    if dtype not in DTYPES or not raw:
        return line
    code, size = DTYPES[dtype]
    values = array.array(code)
    values.frombytes(raw[: len(raw) - len(raw) % size])
    if sys.byteorder != "little":
        values.byteswap()
    q = out.get("quantization") or {}
    scale, zp = q.get("scale") or 0.0, q.get("zero_point") or 0
    if scale and dtype in ("uint8", "int8", "int16"):
        vals = [(v - zp) * scale for v in values]  # dequantize
    else:
        vals = list(values)
    top = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)[:5]
    line += "\n      min={:.4f} max={:.4f} top5={}".format(
        min(vals), max(vals), ", ".join("{}:{:.4f}".format(i, vals[i]) for i in top))
    return line


def main():
    ap = argparse.ArgumentParser(description="TPU Launcher bridge test client (stdlib only)")
    ap.add_argument("model", nargs="?", help="path to a compiled *_edgetpu.tflite model")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--runs", type=int, default=10, help="number of inferences (default 10)")
    ap.add_argument("--input", choices=["zeros", "random"], default="random", help="dummy input contents")
    ap.add_argument("--status-only", action="store_true", help="just print GET /status and exit")
    args = ap.parse_args()

    bridge = Bridge("http://{}:{}".format(args.host, args.port))

    print("== 1. GET /status")
    try:
        status = bridge.status()
    except BridgeError as e:
        print("  ERROR:", e)
        return 2
    print_device(status)
    if args.status_only:
        print_telemetry(status)
        return 0
    if not args.model:
        ap.error("model path required (or use --status-only)")
    if not os.path.isfile(args.model):
        ap.error("model not found: {}".format(args.model))

    model_id = None
    try:
        print("\n== 2. POST /models/load  ({})".format(args.model))
        t0 = time.perf_counter()
        loaded = bridge.load(args.model)
        model_id = loaded["model_id"]
        model = loaded["model"]
        print("  model_id     : {}  (loaded in {:.0f} ms)".format(model_id, (time.perf_counter() - t0) * 1000))
        for t in model["inputs"]:
            print("  input  [{}] {} {} {} ({} bytes)".format(t["index"], t["name"], t["dtype"], t["shape"], t["byte_size"]))
        for t in model["outputs"]:
            print("  output [{}] {} {} {} ({} bytes)".format(t["index"], t["name"], t["dtype"], t["shape"], t["byte_size"]))

        print("\n== 3. POST /models/{}/infer  x{} ({} input)".format(model_id, args.runs, args.input))
        latencies = []
        result = None
        for _ in range(max(1, args.runs)):
            inputs = [make_input(t, args.input) for t in model["inputs"]]
            result = bridge.infer(model_id, inputs)
            latencies.append(result["latency_ms"])
        print("  last inference latency : {:.3f} ms (round trip incl. copies {:.3f} ms)".format(
            result["latency_ms"], result["total_ms"]))
        print("  client-side mean latency over {} runs: {:.3f} ms".format(
            len(latencies), sum(latencies) / len(latencies)))
        print("  outputs:")
        for out in result["outputs"]:
            print(summarize_output(out))

        print("\n== 4. GET /status (telemetry)")
        print_telemetry(bridge.status())
    except BridgeError as e:
        print("  ERROR:", e)
        return 1
    finally:
        if model_id is not None:
            print("\n== 5. POST /models/{}/unload".format(model_id))
            try:
                print("  ", bridge.unload(model_id))
            except BridgeError as e:
                print("  ERROR:", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
