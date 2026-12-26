"""Exercise sampling, draining and per-session quotas with real background writers."""

import asyncio
import fcntl
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from console.backend import create_app
from hs_capture.control import _write, capture_status
from hs_capture.dataset import DatasetWriter


class RecordingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch("hs_capture.control.POLL", 0.01))
        self.api = create_app(root=self.root, state=self.root / "web", profiles={}).test_client()
        self.path = "/api/dataset"
        self.directory = self.root / ".hs-control/dataset"

    def writers(self, count):
        writers = [DatasetWriter(self.root, "m", "v1") for _ in range(count)]
        for writer in writers:
            self.addCleanup(writer.control.thread.join, 1)
            self.addCleanup(writer.control.close)
        self.wait(lambda: self.status()["workers"] == count)
        return writers

    def wait(self, predicate):
        deadline = time.monotonic() + 4
        while not predicate():
            if time.monotonic() > deadline:
                self.fail(f"Timeout with {self.status()}")
            time.sleep(0.01)

    def status(self):
        return self.api.get(self.path + "/status").json

    def start(self, **options):
        response = self.api.post(self.path + "/start", json=options)
        self.assertEqual(response.status_code, 200, response.json)
        self.wait(lambda: self.status()["state"] == "enabled")
        return response.json

    def records(self):
        return [json.loads(p.read_text()) for p in (self.root / "dataset").glob("*.json")]

    def test_shared_budget_and_restart(self):
        writers = self.writers(4)
        session = self.start(max_samples=7, duration_seconds=60)
        with (self.directory / "lock").open("a") as lock:
            # A blocked quota transaction must never block the serving thread.
            fcntl.flock(lock, fcntl.LOCK_EX)
            for i in range(10):
                for writer in writers:
                    writer.submit(str(i), [1], [2], "stop", session["generation"])
            self.assertFalse(self.records())
        self.wait(lambda: self.status()["state"] == "disabled")
        self.assertEqual(len(self.records()), 7)
        self.assertEqual({r["dataset_generation"] for r in self.records()}, {session["generation"]})
        self.assertEqual(self.status()["stop_reason"], "max_samples")
        self.assertEqual(self.api.get("/api/replay").json["recording"]["reserved"], 7)
        self.assertEqual(capture_status(self.root)["state"], "unavailable")
        next_session = self.start(max_samples=1)
        self.assertNotEqual(session["generation"], next_session["generation"])
        writers[0].submit("stale", [1], [2], "stop", session["generation"])
        writers[0].submit("new", [1], [2], "stop", next_session["generation"])
        self.wait(lambda: self.status()["state"] == "disabled")
        self.assertEqual(len(self.records()), 8)
        self.assertIn("new", {r["request_id"] for r in self.records()})

    def test_deadline_without_web_polling_and_idempotent_start(self):
        (writer,) = self.writers(1)
        options = dict(duration_seconds=1, sample_rate=0.1, max_samples=100)
        first = self.start(**options)
        repeat = self.start(**options)
        self.assertEqual(first["generation"], repeat["generation"])
        self.assertEqual(first["expires_at"], repeat["expires_at"])
        conflict = self.api.post(self.path + "/start", json={"duration_seconds": 10})
        self.assertEqual(conflict.status_code, 409)
        self.wait(lambda: not writer.control.enabled)
        self.assertGreaterEqual(time.time(), first["expires_at"] - 0.01)
        writer.submit("late", [1], [2], "stop", first["generation"])
        self.wait(lambda: self.status()["state"] == "disabled")
        self.assertEqual(self.status()["stop_reason"], "duration_seconds")
        self.assertFalse(self.records())

    def test_sample_once_per_stream_and_preserve_response(self):
        (writer,) = self.writers(1)
        self.start(sample_rate=0.1)
        writer.sampler = Mock()
        writer.sampler.random.side_effect = (0.1, 0.09)
        params = SimpleNamespace(n=1, output_kind=SimpleNamespace(name="DELTA"))
        task = SimpleNamespace(task_id="req", request=SimpleNamespace(prompt_token_ids=[1]))

        async def stream():
            for token in (2, 3):
                choice = SimpleNamespace(token_ids=[token], finish_reason="stop")
                yield SimpleNamespace(outputs=[choice], finished=token == 3)

        async def consume():
            for sampled in (False, True):
                source = stream()
                response = writer.observe(source, task, params)
                self.assertEqual(response is not source, sampled)
                self.assertEqual([r.outputs[0].token_ids async for r in response], [[2], [3]])

        asyncio.run(consume())
        self.assertEqual(writer.sampler.random.call_count, 2)
        self.api.post(self.path + "/stop", json={})
        self.wait(lambda: self.status()["state"] == "disabled")
        self.assertEqual(self.status()["stop_reason"], "manual")
        self.assertEqual([r["output_token_ids"] for r in self.records()], [[2, 3]])
        self.assertEqual(self.start()["sample_rate"], 1.0)
        self.assertNotIn("max_samples", self.status())

    def test_invalid_options_and_legacy_worker(self):
        self.directory.mkdir(parents=True)
        _write(self.directory / "old.worker", dict(generation="", enabled=False, failed=False))
        for body in (
            {"sample_rate": 0},
            {"sample_rate": 1.1},
            {"sample_rate": True},
            {"duration_seconds": -1},
            {"duration_seconds": 0.5},
            {"max_samples": True},
            {"max_samples": "10"},
            {"max_samples": None},
            {"max_sample": 10},
        ):
            with self.subTest(body=body):
                self.assertEqual(self.api.post(self.path + "/start", json=body).status_code, 400)
        self.assertEqual(
            self.api.post(self.path + "/start", json={"sample_rate": 0.1}).status_code, 409
        )
        self.assertFalse((self.directory / "command.json").exists())
        self.assertEqual(self.api.post(self.path + "/start", json={}).status_code, 200)
