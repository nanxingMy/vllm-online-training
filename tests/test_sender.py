import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from wsgiref.simple_server import make_server

import numpy as np
from flask import Flask, request
from safetensors.numpy import save_file

from console.backend import create_app


class SenderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        spool = self.root / "spool" / "worker"
        spool.mkdir(parents=True)
        self.received = []
        self.gate = threading.Event()
        self.gate.set()
        mock = Flask("mock")

        @mock.get("/models/")
        def health():
            return [dict(model_endpoint="example", status="ACTIVE")]

        self.load = dict(
            running=1, waiting=0, kv_pct=21, gpu_pct=23, memory_pct=36, ttft_ms=175, tpot_ms=14
        )
        self.headers = []
        self.payloads = []

        @mock.get("/load")
        def metrics():
            return {"model": "example", "timestamp": time.time(), **self.load}

        @mock.post("/chat")
        def completion():
            data = request.json
            if (
                request.headers.get("model_endpoint") != "example"
                or data["model"] != "example"
                or data["stream"]
            ):
                return {}, 400
            value = data["messages"][-1]["content"]
            self.headers.append(dict(request.headers))
            self.payloads.append(data)
            self.received.append(value)
            self.gate.wait(4)
            if value == "error":
                return {}, 503
            rid = "req-" + value
            if value != "missing":
                save_file(
                    dict(
                        hidden_states=np.ones((3, 2, 4), dtype=np.float32),
                        layer_ids=np.array([1, 2]),
                        positions=np.arange(3),
                        token_ids=np.arange(3),
                        offsets=np.array([0, 3]),
                        computed_mask=np.ones((3, 2), dtype=bool),
                    ),
                    spool / (rid + ".safetensors"),
                    metadata=dict(
                        schema="xds-hs-1",
                        architecture="Example",
                        model="example",
                        layers="[1,2]",
                        request_ids=json.dumps([rid + "-worker"]),
                    ),
                )
            return dict(id=rid, usage=dict(total_tokens=4), choices=[dict(index=0)])

        server = make_server("127.0.0.1", 0, mock)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        config = {
            "worker": dict(
                model="example",
                headers=dict(model_endpoint="example"),
                health="/models/",
                metrics="/load",
                url=f"http://127.0.0.1:{server.server_port}/chat",
            )
        }
        with patch("console.backend.sender.load_services", return_value=config):
            self.app = create_app(root=self.root, state=self.root, profiles={})
        self.client = self.app.test_client()

    def upload(self, text):
        return self.client.post(
            "/api/inputs", data={"file": (io.BytesIO(text.encode()), "demo.jsonl")}
        )

    def job(self):
        source = self.upload(
            '{"prompt":"one"}\n\n{"messages":[{"role":"user","content":"two"}]}\n{"prompt":"three"}'
        )
        self.assertEqual(source.status_code, 201)
        return dict(node="worker", dataset=source.json["id"], first=2, last=3, parallel=1)

    def wait_status(self, state):
        for _ in range(300):
            job = self.client.get("/api/jobs").json["jobs"][0]
            if job["status"] == state:
                return job
            time.sleep(0.04)
        self.fail(job)

    def test_http_and_capture(self):
        result = self.client.post("/api/jobs", json=self.job())
        self.assertEqual(result.status_code, 202)
        job = self.wait_status("done")
        self.assertEqual(self.received, ["two", "three"])
        self.assertEqual(job["captured"], 2)
        self.assertEqual(len(self.client.get("/api/samples").json["items"]), 2)
        rows = self.client.get(f"/api/jobs/{job['id']}/results").json
        self.assertEqual([r["seq"] for r in rows], [2, 3])

    def test_bad_upload_and_bounds(self):
        self.assertEqual(self.upload('{"prompt":"ok"}\n{}').status_code, 400)
        self.assertEqual(self.client.get("/api/inputs").json, [])
        job = self.job()
        for bad in [
            dict(first=True),
            dict(last=4),
            dict(first=0),
            dict(parallel=33),
            dict(node="other"),
            dict(rate=-1),
        ]:
            self.assertEqual(self.client.post("/api/jobs", json=job | bad).status_code, 400)
        self.assertFalse(self.received)

    def test_pause_stop_and_exclusion(self):
        self.gate.clear()
        data = self.job()
        key = self.client.post("/api/jobs", json=data).json["id"]
        for _ in range(100):
            if self.received:
                break
            time.sleep(0.02)
        self.assertEqual(self.client.post("/api/jobs", json=data).status_code, 409)
        for action in ["pause", "resume", "pause", "stop"]:
            self.assertEqual(
                self.client.post(f"/api/jobs/{key}/{action}", json={}).status_code, 200
            )
        self.gate.set()
        self.wait_status("stopped")
        self.assertEqual(self.received, ["two"])

    def test_missing_and_http_error(self):
        source = self.upload('{"prompt":"missing"}\n{"prompt":"error"}')
        self.client.post(
            "/api/jobs", json=dict(node="worker", dataset=source.json["id"], first=1, last=2)
        )
        job = self.wait_status("partial")
        self.assertEqual((job["succeeded"], job["failed"], job["captured"]), (1, 1, 0))

    def test_auto_pause_and_resume(self):
        self.load["waiting"] = 1
        data = self.job() | {"title": "load test", "max_tokens": 12}
        with patch("console.backend.sender.monitor.POLL_SECONDS", 0.05):
            key = self.client.post("/api/jobs", json=data).json["id"]
            for _ in range(100):
                job = self.client.get("/api/jobs").json["jobs"][0]
                if job["hold"]:
                    break
                time.sleep(0.02)
            self.assertTrue(job["hold"])
            self.assertEqual(self.received, [])
            self.assertEqual(self.client.post("/api/services/reload", json={}).status_code, 409)
            self.client.post(f"/api/jobs/{key}/pause", json={})
            self.load["waiting"] = 0
            time.sleep(0.3)
            self.assertEqual(self.received, [])
            self.client.post(f"/api/jobs/{key}/resume", json={})
            self.wait_status("done")
            self.assertEqual(self.received, ["two", "three"])
            self.assertEqual(self.payloads[0]["max_tokens"], 12)
            self.assertEqual(self.headers[0]["X-Hidden-States-Capture"], "true")
            self.assertRegex(self.headers[0]["X-Request-Id"], r"^hs_[0-9a-f]{32}$")
            self.assertEqual(self.client.get("/api/inputs").json[0]["sent"], 2)

    def test_load_spike_blocks_following_request(self):
        data = self.job() | {"rate": 1}
        with patch("console.backend.sender.monitor.POLL_SECONDS", 0.1):
            self.client.post("/api/jobs", json=data)
            for _ in range(100):
                if self.received:
                    break
                time.sleep(0.02)
            self.load["waiting"] = 1
            time.sleep(1.25)
            job = self.client.get("/api/jobs").json["jobs"][0]
            self.assertEqual(self.received, ["two"])
            self.assertTrue(job["hold"])
            self.load["waiting"] = 0
            self.wait_status("done")
            self.assertEqual(self.received, ["two", "three"])
