"""Loopback metrics adapter for a single-node NVIDIA XDS deployment."""

import argparse
import json
import math
import os
import subprocess
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def memory_usage(expected):
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        timeout=1,
        text=True,
    )
    rows = [tuple(map(int, line.split(","))) for line in output.splitlines()]
    if len(rows) != expected or any(not 0 <= used <= total or total <= 0 for used, total in rows):
        raise ValueError("Missing GPU")
    return max(100 * used / total for used, total in rows)


def collect(directory, model, engines, gpus):
    command = json.loads((directory / "command.json").read_text())
    if not command["enabled"] or command.get("mode") != "replay":
        raise ValueError("Replay disabled")
    samples = []
    now = time.time()
    for path in directory.glob("*.load"):
        if now - path.stat().st_mtime > 3:
            continue
        data = json.loads(path.read_text())
        if (
            data["generation"] != command["generation"]
            or not 0 <= time.time() - data["timestamp"] < 3
        ):
            continue
        if not 0 <= data["kv_pct"] <= 100 or any(
            not math.isfinite(data[k]) or data[k] < 0 for k in ("running", "waiting")
        ):
            raise ValueError("Invalid metrics")
        samples.append(data)
    if len(samples) != engines:
        raise ValueError("Missing or unexpected engine")
    return dict(
        model=model,
        timestamp=min(s["timestamp"] for s in samples),
        running=sum(s["running"] for s in samples),
        waiting=sum(s["waiting"] for s in samples),
        kv_pct=max(s["kv_pct"] for s in samples),
        memory_pct=memory_usage(gpus),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", type=int, required=True)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--port", type=int, default=18765)
    args = parser.parse_args()
    root = Path(os.environ["HS_ROOT"]) / ".hs-control"
    model = os.environ["HS_MODEL"]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/load":
                self.send_error(404)
                return
            try:
                data = json.dumps(
                    collect(root, model, args.engines, args.gpus), allow_nan=False
                ).encode()
            except (ValueError, TypeError, KeyError, OSError, subprocess.SubprocessError):
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
