import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open

from console.backend import create_app
from hs_capture.config import CaptureConfig
from hs_capture.control import capture_status
from hs_capture.writer import BatchWriter
from tests.xds_server import frontend


class CaptureApiTests(unittest.TestCase):
    def test_capture_window_across_workers(self):
        with tempfile.TemporaryDirectory() as directory, patch("hs_capture.control.POLL", 0.02):
            root = Path(directory)
            self.enterContext(frontend(root))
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
                    prefix=writer.control.replay_prefix,
                )

            self.assertEqual(api.post("/api/capture/start", json={}).status_code, 404)
            writers = [BatchWriter(CaptureConfig(root, (1,)), {}, 0) for _ in range(2)]
            try:
                wait_for(lambda: status().get("workers") == 2)
                self.assertEqual(status()["state"], "disabled")
                with patch("torch.empty_like", side_effect=AssertionError("unexpected copy")):
                    submit(writers[0], "hs_" + "0" * 32)
                self.assertEqual(writers[0].step, 0)
                self.assertFalse((root / "spool").exists())

                legacy = root / ".hs-control" / "command.json"
                legacy.write_text(
                    json.dumps(
                        dict(
                            enabled=True,
                            mode="direct",
                            generation="a" * 32,
                            targets=[w.control.identity for w in writers],
                        )
                    )
                )
                wait_for(
                    lambda: status()["generation"] == "a" * 32 and status()["state"] == "disabled"
                )
                for w in writers:
                    self.assertFalse(w.control.enabled)
                self.assertEqual(api.post("/api/capture/start").status_code, 404)
                with self.assertRaises(ValueError):
                    capture_status(root, True, mode="direct")
                first = capture_status(root, True, mode="replay")
                wait_for(lambda: status()["state"] == "enabled")
                self.assertEqual(
                    capture_status(root, True, mode="replay")["generation"], first["generation"]
                )
                rid = writers[0].control.replay_prefix + "b" * 32
                for w in writers:
                    submit(w, "ordinary-id")
                    self.assertEqual(w.step, 0)
                    submit(w, rid)

                replacement = BatchWriter(CaptureConfig(root, (1,)), {}, 0)
                writers.append(replacement)
                wait_for(lambda: status()["state"] == "partial")
                submit(replacement, "ordinary-id")
                self.assertEqual(replacement.step, 0)
                # Hold one reservation as if a previous async write were still in flight.
                self.assertTrue(writers[0].reserve(1, writers[0].control.replay_prefix))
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
                        self.assertEqual(f.metadata()["request_ids"], json.dumps([rid]))
            finally:
                for w in writers:
                    w.close()
                for w in writers:
                    w.control.thread.join(1)
