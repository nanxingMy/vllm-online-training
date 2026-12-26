import asyncio
import json
import os
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors import safe_open

from console.backend import create_app
from console.backend.sender.replay import Replay, idle, verify
from console.backend.sender.replay_samples import ReplaySample
from hs_capture.config import CaptureConfig
from hs_capture.control import capture_status
from hs_capture.dataset import DatasetWriter
from hs_capture.replay import claim
from hs_capture.writer import BatchWriter
from hs_capture.xds_hs import Capture
from tools.assemble import IncompleteLayerCoverage


class ReplayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_full_length_record_and_optional_replay_limit(self):
        writer = DatasetWriter.__new__(DatasetWriter)
        writer.lock = threading.Lock()
        writer.inflight = 0
        writer.queue = queue.Queue(maxsize=1)
        writer.control = SimpleNamespace(enabled=True, session={"generation": "test"})
        writer.model = "model"
        writer.version = "v1"
        prompt = [1] * 131072
        writer.submit("request", prompt, [2], "stop", "test")
        record, _ = writer.queue.get_nowait()
        directory = self.root / "dataset"
        directory.mkdir()
        (directory / ("a" * 32 + ".json")).write_text(json.dumps(record))
        for limit, expected in ((None, 1), (4096, 0), (131073, 1)):
            replay = Replay(self.root)
            monitor = SimpleNamespace(service={"model": "model"})
            if limit is not None:
                monitor.service["replay_max_tokens"] = limit
            with (
                patch.object(replay, "admit", return_value=True),
                patch.object(replay, "dispatch", return_value=True) as dispatch,
                patch("console.backend.sender.replay.capture_status"),
            ):
                replay.run(monitor, "test", Mock(), (1,), "v1")
            self.assertEqual(replay.saved, expected)
            self.assertEqual(replay.skipped, 1 - expected)
            if expected:
                dispatch.assert_called_once_with(
                    ReplaySample.from_record("a" * 32, record, (1,)), "test", monitor
                )

    def test_incomplete_layers_do_not_block_next_sample(self):
        directory = self.root / "dataset"
        directory.mkdir()
        for key in ("a", "b"):
            (directory / (key * 32 + ".json")).write_text(
                json.dumps(
                    dict(
                        model="model",
                        version="v1",
                        prompt_token_ids=[1],
                        output_token_ids=[ord(key)],
                    )
                )
            )
        replay = Replay(self.root)
        with (
            patch.object(replay, "admit", return_value=True),
            patch.object(replay, "dispatch", side_effect=[IncompleteLayerCoverage(), True]),
            patch("console.backend.sender.replay.capture_status"),
        ):
            replay.run(SimpleNamespace(service={"model": "model"}), "test", Mock(), (1,), "v1")
        self.assertEqual((replay.incomplete, replay.saved, replay.skipped), (1, 1, 0))

    def test_delta_and_cumulative_record_only_final(self):
        writer = DatasetWriter.__new__(DatasetWriter)
        writer.control = SimpleNamespace(enabled=True, session={"generation": "test"})
        writer.submit = Mock()
        task = SimpleNamespace(task_id="business", request=SimpleNamespace(prompt_token_ids=[1]))

        async def consume(delta):
            async def results():
                for tokens, finished in (([2], False), ([3] if delta else [2, 3], True)):
                    choice = SimpleNamespace(token_ids=tokens, finish_reason="stop")
                    yield SimpleNamespace(finished=finished, outputs=[choice])

            return [r async for r in writer.record(results(), task, delta, "test")]

        for delta in (False, True):
            self.assertEqual(len(asyncio.run(consume(delta))), 2)
            writer.submit.assert_called_once_with("business", [1], [2, 3], "stop", "test")
            writer.submit.reset_mock()

    def test_single_claim_and_expiry(self):
        dataset = self.root / "dataset"
        dataset.mkdir()
        key = "a" * 32
        (dataset / (key + ".json")).write_text(
            json.dumps(dict(model="m", version="v", prompt_token_ids=[1], output_token_ids=[2]))
        )
        capture_status(self.root)
        directory = self.root / ".hs-control"
        (directory / "one.worker").write_text(
            json.dumps(
                dict(enabled=False, generation="", failed=False, replay_protocol=2, layers=[1])
            )
        )
        control = capture_status(self.root, True, mode="replay")
        with self.assertRaises(ValueError):
            capture_status(self.root, True)
        replay = self.root / "replay"
        replay.mkdir()
        job = dict(
            protocol=2,
            key=key,
            generation=control["generation"],
            attempt="b" * 32,
            expires=time.time() + 4,
        )
        (replay / "pending.json").write_text(json.dumps(job))
        self.assertEqual(claim(self.root, "m", "v"), (job, [1, 2]))
        self.assertIsNone(claim(self.root, "m", "v"))
        job["expires"] = time.time() - 1
        (replay / "pending.json").write_text(json.dumps(job))
        self.assertIsNone(claim(self.root, "m", "v"))

    def test_mixed_batch_isolation_and_verified_export(self):
        prefix = "hsr_abc_"
        rid = prefix + "example"
        capture = Capture.__new__(Capture)
        capture.disabled = False
        capture.replay = None
        with patch("hs_capture.writer.WorkerControl") as control:
            control.return_value.enabled = True
            control.return_value.replay_prefix = prefix
            writer = BatchWriter(
                CaptureConfig(self.root, (1,)),
                dict(layers="[1]", architecture="test", model="m", schema="xds-hs-1"),
                2,
            )
        capture.writer = writer
        batch = SimpleNamespace(
            req_ids=["business", rid + "-worker", prefix + "decode"],
            query_start_loc_np=[0, 1, 3, 4],
            query_start_loc=torch.tensor([0, 1, 3, 4]),
            is_prefilling_np=[True, True, False],
            prefill_len_np=[1, 2, 1],
            positions=torch.tensor([0, 0, 1, 3]),
            input_ids=torch.tensor([99, 1, 2, 88]),
        )
        capture.submit(batch, [torch.ones((4, 2))], torch.zeros(3, dtype=torch.int32))
        writer.close()
        with safe_open(next(writer.path.glob("*.safetensors")), framework="pt") as f:
            self.assertEqual(json.loads(f.metadata()["request_ids"]), [rid + "-worker"])
            self.assertEqual(f.get_tensor("token_ids").tolist(), [1, 2])
        (self.root / "replay").mkdir()
        key = "a" * 32
        record = dict(model="m", version="v1", prompt_token_ids=[1], output_token_ids=[2])
        sample = ReplaySample.from_record(key, record, (1,))
        for wrong in (
            ReplaySample.from_record(key, record, (2,)),
            ReplaySample.from_record(key, record | {"output_token_ids": [3]}, (1,)),
        ):
            with self.assertRaises(ValueError):
                verify(self.root, wrong, rid)
        self.assertFalse(list((self.root / "verified").iterdir()))
        verify(self.root, sample, rid)
        self.assertTrue((self.root / "verified" / sample.filename).is_file())

    def test_web_stop_while_busy_never_dispatches(self):
        services = self.root / "services.json"
        services.write_text(
            json.dumps(
                {
                    "node": dict(
                        model="m",
                        url="http://localhost/chat",
                        metrics="/resources",
                        replay_instant_metrics="/load",
                    )
                }
            )
        )
        dataset = self.root / "dataset"
        dataset.mkdir()
        (dataset / ("a" * 32 + ".json")).write_text(
            json.dumps(dict(model="m", version="v1", prompt_token_ids=[1], output_token_ids=[2]))
        )
        with (
            patch.dict(os.environ, HS_SERVICES=str(services), HS_REPLAY_SERVICE="node"),
            patch("hs_capture.control.POLL", 0.01),
            patch("console.backend.sender.replay.idle", return_value=False) as idle_probe,
        ):
            api = create_app(root=self.root, state=self.root / "web", profiles={}).test_client()
            writer = BatchWriter(CaptureConfig(self.root, (1,)), {}, 2)
            self.addCleanup(writer.close)

            def wait_for(condition):
                end = time.monotonic() + 4
                while not condition():
                    if time.monotonic() >= end:
                        self.fail("Control did not settle")
                    time.sleep(0.02)

            wait_for(lambda: capture_status(self.root)["state"] == "disabled")
            self.assertEqual(api.post("/api/replay/start", json={}).status_code, 202)
            wait_for(lambda: idle_probe.called)
            status = api.get("/api/replay").json
            self.assertEqual(status["layers"], [1])
            self.assertEqual(status["deduplicated"], 0)
            self.assertEqual(api.post("/xds/v1/hidden-states/start", json={}).status_code, 404)
            self.assertEqual(api.post("/api/replay/start", json={}).status_code, 409)
            self.assertEqual(api.post("/api/replay/stop", json={}).status_code, 202)
            wait_for(lambda: not api.get("/api/replay").json["running"])
            wait_for(lambda: capture_status(self.root)["state"] == "disabled")
            self.assertFalse((self.root / "replay/pending.json").exists())
            self.assertFalse((self.root / "spool").exists())

    def test_native_metrics_fail_closed(self):
        monitor = Mock(service={"replay_instant_metrics": "/metrics"})
        monitor.sample.return_value = SimpleNamespace(
            level="idle", values=dict(waiting=0, running=0, memory_pct=60, kv_pct=10)
        )
        now = time.time()
        data = dict(
            current_parallelism=0,
            prefill_load_token=0,
            prefill_load_capacity=50,
            last_valid_ts=now,
            prefill_last_valid_ts=now,
            decode_last_valid_ts=now,
            working_dte_num=1,
            decode_engines=[{"stale": False}],
        )
        with (
            patch("console.backend.sender.replay.call", return_value=data),
        ):
            self.assertTrue(idle(monitor))
            for key, value in (
                ("current_parallelism", 1),
                ("prefill_load_token", 1),
                ("last_valid_ts", now - 60),
                ("decode_engines", []),
            ):
                with patch.dict(data, {key: value}):
                    self.assertFalse(idle(monitor))
