"""The model-facing adapter must tolerate capture-side faults."""

import os
import tempfile
import unittest
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hs_capture.xds_hs import Capture, configure


class CaptureIsolationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = SimpleNamespace(aux_hidden_state_layers=(2, 4))
        self.model.set_aux_hidden_state_layers = lambda ids: setattr(
            self.model, "aux_hidden_state_layers", ids
        )
        self.runner = SimpleNamespace(
            model=self.model,
            use_pp=False,
            pcp_manager=None,
            dcp_size=1,
            cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
            is_pooling_model=False,
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(num_hidden_layers=5), model="test"
            ),
            use_aux_hidden_state_outputs=True,
        )
        self.batch = SimpleNamespace(
            req_ids=["hsr_test_" + "1" * 32],
            is_prefilling_np=[True],
            query_start_loc_np=[0, 1],
            num_tokens=1,
            input_ids=torch.tensor([9]),
            positions=torch.tensor([0]),
            query_start_loc=torch.tensor([0, 1]),
            prefill_len_np=[1],
        )
        self.env = patch.dict(
            os.environ,
            {
                "VLLM_HS_DIR": str(self.root),
                "VLLM_HS_LAYERS": "1,4",
                "VLLM_HS_MAX_BATCHES": "1",
            },
            clear=True,
        )
        # Exercise data-path faults with capture active, independently of the HTTP switch.
        control = patch("hs_capture.writer.WorkerControl")
        mock = control.start().return_value
        mock.enabled = True
        mock.replay_prefix = "hsr_test_"
        self.addCleanup(control.stop)
        self.env.start()
        self.addCleanup(self.env.stop)

    def capture(self):
        capture = Capture(self.runner, self.root, 0)
        self.addCleanup(capture.close)
        return capture

    def test_disabled(self):
        del os.environ["VLLM_HS_DIR"]
        self.assertIsNone(configure(self.runner))
        self.assertEqual(self.model.aux_hidden_state_layers, (2, 4))
        self.assertFalse((self.root / "spool").exists())

    def test_invalid_layer_restores_speculator(self):
        def setter(ids):
            self.model.aux_hidden_state_layers = ids
            if 1 in ids:
                raise ValueError("unsupported")

        self.model.set_aux_hidden_state_layers = setter
        with (
            patch.dict(
                "sys.modules",
                {"vllm.distributed": SimpleNamespace(get_tensor_model_parallel_rank=lambda: 0)},
            ),
            self.assertLogs("xds_hs", level="ERROR"),
        ):
            self.assertIsNone(configure(self.runner))
        self.assertEqual(self.model.aux_hidden_state_layers, (2, 4))

    def test_queue_does_not_wait_and_retains_draft_identity(self):
        capture = self.capture()
        aux = [torch.ones((1, 2)) * i for i in capture.all_layers]
        pending, draft = capture.split(aux, False)
        self.assertIs(draft[0], aux[1])
        self.assertIs(draft[1], aux[2])
        self.assertTrue(capture.writer.reserve(1, "hsr_test_"))
        try:
            capture.submit(self.batch, pending, torch.tensor([0]))
            self.assertEqual(capture.writer.dropped, 1)
        finally:
            capture.writer.release(1)

    def test_malformed_and_unwritable_batches(self):
        (self.root / "spool").touch()
        capture = self.capture()
        with self.assertLogs(level="ERROR"):
            capture.submit(self.batch, [], torch.tensor([0]))
            capture.submit(self.batch, [torch.ones(1, 2)] * 2, torch.tensor([0]))
            capture.close()
        self.assertEqual(capture.writer.errors, 2)
        self.assertEqual(capture.writer.used, 0)

    def test_writer_start_failure_keeps_draft(self):
        with (
            patch("hs_capture.xds_hs.BatchWriter", side_effect=OSError),
            self.assertLogs("xds_hs", level="ERROR"),
        ):
            capture = self.capture()
        self.assertEqual(capture.split(["extra", "a", "b"], False), (None, ["a", "b"]))

    def test_failed_setter_and_failed_rollback_restore_native_layout(self):
        def broken_setter(ids):
            self.model.aux_hidden_state_layers = (1,)
            raise RuntimeError("setter failed twice")

        self.model.set_aux_hidden_state_layers = broken_setter
        with (
            patch.dict(
                "sys.modules",
                {"vllm.distributed": SimpleNamespace(get_tensor_model_parallel_rank=lambda: 0)},
            ),
            self.assertLogs("xds_hs", level="ERROR"),
        ):
            self.assertIsNone(configure(self.runner))
        self.assertEqual(self.model.aux_hidden_state_layers, (2, 4))
        self.assertTrue(self.runner.use_aux_hidden_state_outputs)

    def test_native_only_output_disables_capture_but_preserves_draft(self):
        capture = self.capture()
        native = [object(), object()]
        with self.assertLogs("xds_hs", level="ERROR"):
            pending, draft = capture.split(native, False)
        self.assertIsNone(pending)
        self.assertIs(draft, native)
        self.assertEqual(capture.split(["extra", *native], False), (None, native))

    def test_copy_failures_stop_staging_even_if_logging_fails(self):
        capture = self.capture()
        writer = capture.writer
        states = [torch.ones(1, 2)] * 2
        with (
            patch("torch.empty_like", side_effect=MemoryError) as copy,
            patch("hs_capture.writer.log.exception", side_effect=OSError),
        ):
            for _ in range(8):
                capture.submit(self.batch, states, torch.tensor([0]))
        self.assertEqual(copy.call_count, writer.MAX_FAILURES)
        self.assertTrue(writer.disabled)
        self.assertEqual((writer.used, writer.inflight), (0, 0))
        self.assertEqual(capture.split(["extra", "a", "b"], False), (None, ["a", "b"]))

    def test_stalled_storage_does_not_block_shutdown(self):
        capture = self.capture()
        writer = capture.writer
        started, unblock, closed = Event(), Event(), Event()

        def stall(*args):
            started.set()
            unblock.wait(3)

        def close():
            capture.close()
            closed.set()

        try:
            with patch.object(writer, "save", stall), patch.object(writer, "CLOSE_TIMEOUT", 0.02):
                capture.submit(self.batch, [torch.ones(1, 2)] * 2, torch.tensor([0]))
                self.assertTrue(started.wait(1))
                Thread(target=close, daemon=True).start()
                self.assertTrue(closed.wait(1))
                self.assertTrue(writer.thread.is_alive())
        finally:
            unblock.set()
            writer.thread.join(1)
        self.assertFalse(writer.thread.is_alive())
        self.assertEqual(writer.inflight, 0)
