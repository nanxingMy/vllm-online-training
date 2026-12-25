import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open

from console.backend import create_app
from hs_capture.config import CaptureConfig
from hs_capture.writer import BatchWriter


class CaptureApiTests(unittest.TestCase):
    def test_capture_window_across_workers(self):
        with tempfile.TemporaryDirectory() as directory, patch("hs_capture.control.POLL", 0.02):
            root = Path(directory)
            api = create_app(root=root, state=root / "web", profiles={}).test_client()

            def wait_for(predicate):
                end = time.monotonic() + 4
                while not predicate():
                    if time.monotonic() >= end:
                        self.fail("Capture workers did not converge")
                    time.sleep(0.01)

            def status():
                return api.get("/api/capture").json

            def submit(writer, req_id):
                ids = torch.tensor([1])
                writer.submit(
                    [req_id],
                    [ids[:, None]],
                    1,
                    ids,
                    ids,
                    torch.tensor([0, 1]),
                    torch.tensor([0]),
                    [1],
                )

            self.assertEqual(api.post("/api/capture/start", json={}).status_code, 503)
            writers = [BatchWriter(CaptureConfig(root, (1,)), {}, 0) for _ in range(2)]
            try:
                wait_for(lambda: status()["workers"] == 2)
                self.assertEqual(status()["state"], "disabled")
                with patch("torch.empty_like", side_effect=AssertionError("unexpected copy")):
                    submit(writers[0], "hs_" + "0" * 32)
                self.assertEqual(writers[0].step, 0)
                self.assertFalse((root / "spool").exists())

                first = api.post("/api/capture/start", json={}).json
                wait_for(lambda: status()["state"] == "enabled")
                self.assertEqual(
                    api.post("/api/capture/start", json={}).json["generation"], first["generation"]
                )
                for w in writers:
                    submit(w, "ordinary-id")

                replacement = BatchWriter(CaptureConfig(root, (1,)), {}, 0)
                writers.append(replacement)
                wait_for(lambda: status()["state"] == "partial")
                submit(replacement, "ordinary-id")
                self.assertEqual(replacement.step, 0)
                # Hold one reservation as if a previous async write were still in flight.
                self.assertTrue(writers[0].reserve(1))
                try:
                    stop = api.post("/api/capture/stop", json={})
                    self.assertEqual(stop.status_code, 202)
                    wait_for(lambda: not writers[0].control.enabled)
                    self.assertEqual(status()["state"], "stopping")
                    step = writers[0].step
                    submit(writers[0], "another-request")
                    self.assertEqual(writers[0].step, step)
                finally:
                    writers[0].release(1)
                wait_for(lambda: status()["state"] == "disabled")
                for w in writers:
                    submit(w, "hs_" + "1" * 32)
                self.assertEqual([w.saved for w in writers], [1, 1, 0])
                for shard in (root / "spool").glob("*/*.safetensors"):
                    with safe_open(shard, framework="pt") as f:
                        self.assertEqual(f.metadata()["request_ids"], '["ordinary-id"]')
            finally:
                for w in writers:
                    w.close()
                for w in writers:
                    w.control.thread.join(1)
