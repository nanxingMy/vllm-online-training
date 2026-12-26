"""Replay an on-disk dataset through the Web API with a CPU-only Prefill stand-in."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from console.backend import create_app
from console.backend.sender.replay import Replay
from console.backend.sender.replay_samples import ReplaySample
from hs_capture.config import CaptureConfig
from hs_capture.control import _write, capture_status
from hs_capture.replay import claim
from hs_capture.writer import BatchWriter
from tests.xds_server import frontend


class ReplayDedupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.control = self.root / ".hs-control"
        for folder in ("dataset", "spool", ".hs-control/dataset"):
            (self.root / folder).mkdir(parents=True)
        self.record = dict(model="m", version="v1", prompt_token_ids=[1, 2], output_token_ids=[3])
        self.store("b")
        self.store("c")
        self.calls = self.enterContext(frontend(self.root))
        self.enterContext(patch("hs_capture.control.POLL", 0.01))
        self.writer = None
        self.addCleanup(self.close_writer)
        self.enterContext(patch.object(Replay, "admit", return_value=True))
        self.worker = dict(generation="", failed=False, enabled=False, replay_protocol=2)

    def store(self, key, **changes):
        _write(
            self.root / "dataset" / (key * 32 + ".json"),
            self.record | {"request_id": key} | changes,
        )

    def close_writer(self):
        if self.writer:
            self.writer.close()
            self.writer.control.thread.join(1)

    def start(self, layers, version):
        self.close_writer()
        self.writer = BatchWriter(CaptureConfig(self.root, tuple(layers)), {}, 0)
        deadline = time.monotonic() + 2
        while not (self.control / (self.writer.control.identity + ".worker")).exists():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
        _write(
            self.control / "dataset/record.worker", self.worker | {"model": "m", "version": version}
        )
        api = create_app(root=self.root, state=self.root / "web", profiles={}).test_client()
        return api, api.post("/api/replay/start", json={})

    def replay(self, layers=(1,), version="v1", cancel=False):
        # A fresh Web app each round ensures no in-memory state is required for recovery.
        api, response = self.start(layers, version)
        self.assertEqual(response.status_code, 202, response.json)
        deadline = time.monotonic() + 4
        attempts = 0
        while (status := api.get("/api/replay").json)["running"]:
            self.assertLess(time.monotonic(), deadline)
            item = claim(self.root, "m", version)
            if item is None:
                time.sleep(0.01)
                continue
            attempts += 1
            job, tokens = item
            attempt = job["attempt"]
            rid = f"hsr_{job['generation']}_{attempt}"
            n = len(tokens)
            if not cancel:
                save_file(
                    dict(
                        token_ids=torch.tensor(tokens),
                        positions=torch.arange(n),
                        layer_ids=torch.tensor(layers),
                        offsets=torch.tensor([0, n]),
                        hidden_states=torch.ones(n, len(layers), 2),
                        computed_mask=torch.ones(n, len(layers), dtype=torch.bool),
                    ),
                    self.root / "spool" / (rid + ".safetensors"),
                    metadata=dict(
                        schema="xds-hs-1",
                        model="m",
                        architecture="test",
                        layers=json.dumps(layers),
                        request_ids=json.dumps([rid]),
                    ),
                )
            _write(
                self.root / "replay" / (attempt + ".done"), dict(ok=not cancel, cancelled=cancel)
            )
        self.assertEqual(status["message"], "本轮已完成")
        self.assertEqual(capture_status(self.root)["state"], "disabled")
        self.assertEqual(self.calls.count(("POST", "start")), self.calls.count(("POST", "stop")))
        self.assertEqual(attempts, status["saved"] + status["cancelled"])
        return attempts, status["deduplicated"], status["skipped"]

    def test_repeat_restart_change_layers_and_delete(self):
        self.assertEqual(self.replay(), (1, 1, 0))
        original = next((self.root / "verified").glob("*.safetensors"))
        before = original.read_bytes()
        self.store("a")  # A new UUID sorting before the one that published the result.
        self.assertEqual(self.replay(), (0, 3, 0))
        self.assertEqual(self.replay((2, 4)), (1, 2, 0))
        self.assertEqual(original.read_bytes(), before)
        self.assertEqual(self.replay(), (0, 3, 0))
        original.unlink()
        self.assertEqual(self.replay(), (1, 2, 0))
        self.assertEqual(len(list((self.root / "verified").glob("*.safetensors"))), 2)

    def test_cancelled_retries_next_round_only(self):
        self.assertEqual(self.replay(cancel=True), (1, 1, 0))
        self.assertFalse((self.root / "verified").exists())
        self.assertEqual(self.replay(), (1, 1, 0))

    def test_legacy_uuid_and_mismatched_layers(self):
        self.assertEqual(self.replay(), (1, 1, 0))
        original = next((self.root / "verified").glob("*.safetensors"))
        legacy = original.with_name("replay_" + "b" * 32 + ".safetensors")
        original.rename(legacy)
        self.store("a")
        self.assertEqual(self.replay(), (0, 3, 0))
        self.assertEqual(self.replay((2,)), (1, 2, 0))
        self.assertTrue(legacy.exists())

    def test_version_model_and_prompt_boundary(self):
        self.store("d", prompt_token_ids=[1], output_token_ids=[2, 3])
        self.store("e", version="v2")
        self.store("f", model="other")
        self.assertEqual(self.replay(), (2, 1, 2))
        self.assertEqual(self.replay(version="v2"), (1, 0, 4))
        original = ReplaySample.from_record("b", self.record, (1,))
        for changes in (
            dict(model="other"),
            dict(output_token_ids=[9]),
            dict(prompt_token_ids=[9]),
        ):
            different = ReplaySample.from_record("b", self.record | changes, (1,))
            self.assertNotEqual(original.digest, different.digest)

    def test_missing_or_inconsistent_layers_refuse_before_command(self):
        for fields in ({}, {"layers": [2]}):
            _write(self.control / "other.worker", self.worker | fields)
            _, response = self.start([1], "v1")
            self.assertEqual(response.status_code, 409)
            self.assertFalse((self.control / "command.json").exists())
