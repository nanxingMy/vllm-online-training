"""Web control must use authenticated, generation-scoped XDS HTTP requests."""

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from console.backend import create_app
from console.backend.sender.xds_capture import CaptureError, XdsCapture
from hs_capture.config import CaptureConfig
from hs_capture.control import capture_status
from hs_capture.writer import BatchWriter
from tests.xds_server import frontend


class HttpCaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.calls = self.enterContext(frontend(self.root))
        self.enterContext(patch("hs_capture.control.POLL", 0.01))
        self.service = json.loads((self.root / "services.json").read_text())["node"]
        self.api = create_app(root=self.root, state=self.root / "web", profiles={}).test_client()
        writer = BatchWriter(CaptureConfig(self.root, (1,)), {}, 2)
        self.addCleanup(writer.control.thread.join, 1)
        self.addCleanup(writer.close)
        self.wait(lambda: capture_status(self.root)["state"] == "disabled")

    def wait(self, condition, timeout=4):
        deadline = time.monotonic() + timeout
        while not condition():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.02)

    def test_no_credential_or_legacy_frontend_never_starts(self):
        with patch.dict(os.environ, XDS_HS_CONTROL_TOKEN=""):
            self.assertEqual(self.api.post("/api/replay/start", json={}).status_code, 400)
        self.assertFalse(self.calls)
        with patch("console.backend.sender.xds_capture.HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = b'{"state":"disabled","mode":"replay"}'
            self.assertEqual(self.api.post("/api/replay/start", json={}).status_code, 409)
            connection.return_value.request.assert_called_once()
            self.assertEqual(connection.return_value.request.call_args.args[0], "GET")
            response.read.side_effect = TimeoutError
            self.assertEqual(self.api.post("/api/replay/start", json={}).status_code, 502)
        self.assertFalse((self.root / ".hs-control/command.json").exists())
        self.assertFalse((self.root / "replay/pending.json").exists())

    def test_auto_expiry_and_delayed_renewal(self):
        client = XdsCapture(self.service)
        with patch("xds.hs_capture.control.REPLAY_LEASE", 0.4):
            generation = client.start()
        self.wait(lambda: client.status()["state"] == "enabled")
        self.wait(lambda: capture_status(self.root)["state"] == "disabled")
        with self.assertRaises(CaptureError) as error:
            client._request("start", {"managed": True, "generation": generation})
        self.assertEqual(error.exception.code, 409)
        self.assertEqual(client.status()["state"], "disabled")

    def test_renewal_and_emergency_stop_cannot_reopen_session(self):
        client = XdsCapture(self.service)
        generation = client.start()
        expires = client.status()["expires_at"]
        cancelled = threading.Event()
        with patch("console.backend.sender.xds_capture.RENEW_INTERVAL", 0.1):
            with self.assertRaises(CaptureError), client.maintain(generation, cancelled):
                self.wait(lambda: client.status()["expires_at"] > expires)
                self.assertIn(self.api.post("/api/capture/stop", json={}).status_code, (200, 202))
                self.assertTrue(cancelled.wait(2))
        self.wait(lambda: client.status()["state"] == "disabled")

    def test_real_idle_window_then_stop_unclaimed_job(self):
        dataset = self.root / "dataset"
        dataset.mkdir()
        (dataset / ("b" * 32 + ".json")).write_text(
            json.dumps(dict(model="m", version="v1", prompt_token_ids=[1], output_token_ids=[2]))
        )
        pending = self.root / "replay/pending.json"
        with patch("console.backend.sender.replay.idle", return_value=True):
            before = time.monotonic()
            self.assertEqual(self.api.post("/api/replay/start", json={}).status_code, 202)
            self.wait(pending.exists, timeout=10)
            self.assertGreaterEqual(time.monotonic() - before, 5)
            status = self.api.get("/api/capture").json
            self.assertEqual(status["state"], "enabled")
            self.assertEqual(status["generation"], json.loads(pending.read_text())["generation"])
            self.assertEqual(self.api.post("/api/replay/stop", json={}).status_code, 202)
            self.wait(lambda: not self.api.get("/api/replay").json["running"])
        self.assertFalse(pending.exists())
        self.assertEqual(capture_status(self.root)["state"], "disabled")

    def test_scheduler_failure_still_stops_via_http(self):
        with (
            patch("console.backend.sender.replay.Replay.process", side_effect=OSError),
            self.assertLogs("console.backend.sender.replay", level="ERROR"),
        ):
            self.assertEqual(self.api.post("/api/replay/start", json={}).status_code, 202)
            self.wait(lambda: not self.api.get("/api/replay").json["running"])
        self.assertIn(("POST", "stop"), self.calls)
        self.assertEqual(capture_status(self.root)["state"], "disabled")
