import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open

from console.backend.sender.monitor import Monitor, Sample, evaluate, observe, read_scrape
from hs_capture.config import CaptureConfig
from hs_capture.writer import BatchWriter


class LoadTests(unittest.TestCase):
    service = {"model": "demo", "metrics": "/load"}
    base = dict(model="demo", timestamp=100, waiting=0, running=0, kv_pct=10)

    def test_boundaries(self):
        for field, value, level, allowed in [
            ("running", 0, "idle", (8, 8)),
            ("running", 4, "low", (4, 2)),
            ("running", 6, "medium", (1, 0.5)),
            ("waiting", 1, "high", (0, 0)),
            ("kv_pct", 75, "high", (0, 0)),
            ("memory_pct", 95, "high", (0, 0)),
            ("gpu_pct", 85, "high", (0, 0)),
            ("ttft_ms", 1000, "high", (0, 0)),
            ("tpot_ms", 100, "high", (0, 0)),
            ("timestamp", 89, "unknown", (0, 0)),
        ]:
            sample = evaluate(self.base | {field: value}, self.service, 100)
            self.assertEqual((sample.level, sample.capacity(8, 8)), (level, allowed))
        self.assertEqual(Sample("low", "").capacity(1, 1), (1, 1))

    @patch("console.backend.sender.monitor.available", return_value=True)
    @patch("console.backend.sender.monitor.call")
    def test_unreliable_samples_stop_dispatch(self, call, health):
        for data in [
            {},
            self.base | dict(timestamp=10**12),
            self.base | dict(waiting=True),
            self.base | dict(kv_pct=float("nan")),
            self.base | dict(model="other"),
        ]:
            call.return_value = data
            self.assertEqual(observe(self.service).capacity(1, 1), (0, 0))
        self.assertEqual(observe({"model": "demo"}).level, "unknown")
        call.side_effect = TimeoutError
        self.assertEqual(observe(self.service).level, "unknown")
        health.return_value = False
        self.assertEqual(observe(self.service).level, "offline")

    def test_direct_metrics(self):
        scrape = """vllm:num_requests_running{model_name="demo"} 2
vllm:num_requests_waiting{model_name="demo",engine="a"} 0
vllm:num_requests_waiting{model_name="demo",engine="b"} 2
vllm:num_requests_waiting{model_name="other"} 15
vllm:kv_cache_usage_perc 0.65
DCGM_FI_DEV_GPU_UTIL 50
"""
        data = read_scrape(scrape, self.service)
        self.assertEqual(data["kv_pct"], 65)
        self.assertEqual(data["waiting"], 2)
        self.assertEqual(evaluate(data, self.service, data["timestamp"]).level, "high")

    def test_prometheus_vector(self):
        rows = [
            dict(metric=dict(field=k, model="demo"), value=[100, str(self.base[k])])
            for k in ["running", "waiting", "kv_pct"]
        ]
        data = {"status": "success", "data": {"resultType": "vector", "result": rows}}
        self.assertEqual(evaluate(data, self.service, 101).level, "idle")
        self.assertEqual(
            evaluate(data, self.service | dict(limits=dict(ttft_ms=20)), 101).level, "unknown"
        )
        rows.append(rows[0])
        with self.assertRaises(ValueError):
            evaluate(data, self.service, 101)

    @patch("console.backend.sender.monitor.POLL_SECONDS", 0)
    @patch("console.backend.sender.monitor.observe")
    def test_recovery_requires_distinct_samples(self, probe):
        probe.side_effect = [
            Sample(level, "", {}, stamp)
            for level, stamp in [
                ("high", 1),
                ("idle", 2),
                ("idle", 2),
                ("unknown", 3),
                ("idle", 4),
                ("idle", 5),
            ]
        ]
        monitor = Monitor(self.service)
        self.assertEqual(
            [monitor.sample().level for _ in range(6)],
            ["high", "recovering", "recovering", "unknown", "recovering", "idle"],
        )


class IsolationTests(unittest.TestCase):
    @patch("hs_capture.writer.WorkerControl")
    def test_mixed_batch(self, control):
        control.return_value.enabled = True
        with tempfile.TemporaryDirectory() as directory:
            config = CaptureConfig(Path(directory), (1, 2))
            writer = BatchWriter(config, {}, 2)
            prefix = "hsr_" + "a" * 32 + "_"
            control.return_value.replay_prefix = prefix
            key = prefix + "b" * 32 + "-worker"
            ids = ["business", key, "other"]
            values = torch.arange(1, 8)
            writer.submit(
                ids,
                [values[:, None], values[:, None]],
                7,
                values,
                torch.tensor([0, 1, 0, 1, 2, 0, 1]),
                torch.tensor([0, 2, 5, 7]),
                torch.tensor([0, 1, 0]),
                [2, 3, 2],
                torch.tensor([2, 3]),
                prefix=prefix,
            )
            self.assertEqual(writer.step, 0)
            selected = values[2:5]
            writer.submit(
                [key],
                [selected[:, None], selected[:, None]],
                3,
                selected,
                torch.tensor([0, 1, 2]),
                torch.tensor([0, 3]),
                torch.tensor([1]),
                [3],
                torch.tensor([1, 2]),
                row_offset=2,
                prefix=prefix,
            )
            writer.close()
            self.assertEqual(writer.saved, 1)
            with safe_open(next(writer.path.glob("*.safetensors")), framework="pt") as f:
                self.assertEqual(json.loads(f.metadata()["request_ids"]), [key])
                self.assertEqual(f.get_tensor("token_ids").tolist(), [3, 4])
                self.assertEqual(f.get_tensor("hidden_states")[:, 0, 0].tolist(), [3, 4])
                self.assertEqual(f.get_tensor("offsets").tolist(), [0, 2])
                self.assertEqual(f.get_tensor("prefill_lengths").tolist(), [3])
                self.assertEqual(f.get_tensor("computed_mask")[:, 1].tolist(), [True, False])
