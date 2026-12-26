import asyncio
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from console.backend.sender.monitor import evaluate
from console.backend.sender.replay import Replay, ReplayCancelled, idle
from hs_capture.control import _write
from hs_capture.replay import guarded_generate
from hs_capture.xds_hs import enable_replay_rows


class GuardTests(unittest.TestCase):
    def test_metrics_required_and_thresholds(self):
        now = time.time()
        data = dict(model="m", timestamp=now, waiting=0, running=0, memory_pct=90, kv_pct=20)
        monitor = Mock(service=dict(model="m"))

        def allowed(**extra):
            monitor.sample.return_value = evaluate(data | extra, monitor.service, now)
            return idle(monitor)

        self.assertTrue(allowed())
        for field, value in dict(
            waiting=1,
            running=1,
            kv_pct=75,
            memory_pct=95,
            ttft_ms=1000,
            tpot_ms=100,
            timestamp=now - 11,
        ).items():
            with self.subTest(field=field):
                self.assertFalse(allowed(**{field: value}))
        monitor.service["limits"] = {"tpot_ms": 50}
        self.assertFalse(allowed())
        self.assertTrue(allowed(tpot_ms=49))
        del data["memory_pct"]
        self.assertFalse(allowed(tpot_ms=40))

    def test_request_slot_reuse(self):
        class State:
            __module__ = "vllm.models.deepseek_v41.nvidia.model_state"
            decoder_replay_layers = object()
            _keeps_rows_np = [False, False]

            def add_request(self, req_index, new_req_data):
                self._keeps_rows_np[req_index] = new_req_data.native

        state = State()
        enable_replay_rows(state)
        rid = "hsr_" + "a" * 32 + "_" + "b" * 32

        def add(index, name, marker=None, native=False):
            state.add_request(
                index,
                SimpleNamespace(
                    req_id=name,
                    native=native,
                    sampling_params=SimpleNamespace(extra_args={"hs_replay": marker}),
                ),
            )

        add(0, rid + "-12345678", rid)
        add(1, "business", rid)
        self.assertEqual(state._keeps_rows_np, [True, False])
        add(0, "business")
        add(1, "business", native=True)
        self.assertEqual(state._keeps_rows_np, [False, True])
        add(1, rid, "unrelated")
        self.assertFalse(state._keeps_rows_np[1])

    def test_revoke_before_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            replay = Replay(Path(tmp))
            replay.directory.mkdir()
            with (
                patch("console.backend.sender.replay.idle", return_value=False),
                self.assertRaises(ReplayCancelled),
            ):
                replay.dispatch(SimpleNamespace(key="a" * 32), "gen", Mock())
            self.assertFalse(list(replay.directory.iterdir()))


class EngineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "replay").mkdir()
        (self.root / ".hs-control").mkdir()
        self.job = dict(attempt="b" * 32, generation="a" * 32)
        self.lease = self.root / "replay" / (self.job["attempt"] + ".lease")
        _write(self.lease, dict(generation=self.job["generation"], until=time.time() + 2))
        _write(
            self.root / ".hs-control/command.json",
            dict(enabled=True, targets=[], mode="replay", generation=self.job["generation"]),
        )
        self.active = {}
        self.engine = SimpleNamespace(
            engine=SimpleNamespace(output_processor=SimpleNamespace(external_req_ids=self.active))
        )

    async def test_preemption(self):
        for reason in ("business", "lease"):
            self.active.clear()
            started = asyncio.Event()
            stopped = asyncio.Event()

            async def generate(*args, started=started, stopped=stopped):
                self.active["hsr_" + self.job["generation"] + "_" + self.job["attempt"]] = [1]
                started.set()
                try:
                    await asyncio.sleep(5)
                finally:
                    stopped.set()

            with patch("hs_capture.replay.generate", generate):
                task = asyncio.create_task(guarded_generate(self.engine, self.root, self.job, [1]))
                await asyncio.wait_for(started.wait(), 1)
                await asyncio.sleep(0.15)
                self.assertFalse(stopped.is_set())
                if reason == "business":
                    self.active["business"] = [2]
                else:
                    self.lease.unlink()
                self.assertFalse(await asyncio.wait_for(task, 1))
                self.assertTrue(stopped.is_set())
                if reason == "business":
                    self.assertEqual(self.active["business"], [2])

    async def test_web_stop_cancels_claimed_job_before_publish(self):
        replay = Replay(self.root)
        started = threading.Event()
        stopped = asyncio.Event()

        async def generate(*args):
            started.set()
            try:
                await asyncio.sleep(5)
            finally:
                stopped.set()

        def stop():
            if started.wait(2):
                replay.stop.set()

        monitor = Mock()
        pending = replay.directory / "pending.json"
        with (
            patch("hs_capture.replay.generate", generate),
            patch("console.backend.sender.replay.idle", return_value=True),
            patch("console.backend.sender.replay.verify") as verify,
        ):
            task = asyncio.create_task(
                asyncio.to_thread(
                    replay.dispatch, SimpleNamespace(key="a" * 32), self.job["generation"], monitor
                )
            )
            try:
                async with asyncio.timeout(3):
                    while not pending.exists():
                        await asyncio.sleep(0.01)
                    job = json.loads(pending.read_text())
                    pending.unlink()
                    stopper = asyncio.create_task(asyncio.to_thread(stop))
                    ok = await guarded_generate(self.engine, self.root, job, [1])
                    await stopper
                    self.assertFalse(ok)
                    self.assertTrue(stopped.is_set())
            finally:
                replay.stop.set()
                if "job" in locals():
                    _write(
                        replay.directory / (job["attempt"] + ".done"),
                        dict(ok=False, cancelled=True),
                    )
                with self.assertRaises(ReplayCancelled):
                    await asyncio.wait_for(task, 2)
            verify.assert_not_called()
            self.assertFalse((replay.directory / (job["attempt"] + ".lease")).exists())

    async def test_expiry_or_existing_business(self):
        with patch("hs_capture.replay.generate") as generate:
            self.active["business"] = [1]
            self.assertFalse(await guarded_generate(self.engine, self.root, self.job, [1]))
            self.active.clear()
            self.lease.write_text(
                json.dumps(dict(generation=self.job["generation"], until=time.time() - 1))
            )
            self.assertFalse(await guarded_generate(self.engine, self.root, self.job, [1]))
            generate.assert_not_called()

    async def test_full_prompt_and_marker(self):
        tokens = [1] * 47345

        async def generate(prompt, params, rid):
            self.assertEqual(prompt["prompt_token_ids"], tokens)
            self.assertEqual(params.extra_args, {"hs_replay": rid})
            self.assertFalse(hasattr(params, "prompt_logprobs"))
            yield SimpleNamespace(finished=True)

        self.engine.engine.generate = generate
        self.engine._vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=1048576, get_vocab_size=lambda: 100)
        )
        with patch.dict(sys.modules, vllm=SimpleNamespace(SamplingParams=SimpleNamespace)):
            self.assertTrue(await guarded_generate(self.engine, self.root, self.job, tokens))


class SnapshotTests(unittest.TestCase):
    def test_snapshot_membership_and_freshness(self):
        from tools.replay_metrics import collect

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("tools.replay_metrics.memory_usage", return_value=87),
        ):
            root = Path(tmp)
            _write(root / "command.json", dict(enabled=True, mode="replay", generation="x"))
            sample = dict(timestamp=time.time(), generation="x", kv_pct=20, waiting=0, running=1)
            _write(root / "first.load", sample)
            for changes in (
                dict(generation="old"),
                dict(timestamp=time.time() - 5),
                dict(kv_pct=120),
            ):
                _write(root / "second.load", sample | changes)
                with self.assertRaises(ValueError):
                    collect(root, "m", 2, 8)
            _write(root / "second.load", sample | dict(kv_pct=76))
            data = collect(root, "m", 2, 8)
            self.assertEqual((data["running"], data["kv_pct"], data["memory_pct"]), (2, 76, 87))

    def test_memory_uses_busiest_device(self):
        from tools.replay_metrics import memory_usage

        with patch("tools.replay_metrics.subprocess.check_output", return_value="2,10\n9,10\n"):
            self.assertEqual(memory_usage(2), 90)
            with self.assertRaises(ValueError):
                memory_usage(3)
