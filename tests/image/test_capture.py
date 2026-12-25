import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from assemble import assemble
from safetensors.torch import load_file
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3
from vllm.models.deepseek_v41.nvidia.model import DeepseekV4Model
from vllm.models.glm5next.common.model import Glm5NextModel
from vllm.v1.worker.gpu import model_runner
from vllm_xds_engine import hidden_states_patch
from vllm_xds_patch.patch_registration import XDSHiddenStates

from xds.hs_capture.config import CaptureConfig
from xds.hs_capture.control import capture_status
from xds.hs_capture.writer import BatchWriter
from xds.hs_capture.xds_hs import Capture, configure


def enable(writer):
    deadline = time.monotonic() + 10
    root = writer.config.root
    while not (writer.control.directory / (writer.control.identity + ".worker")).is_file():
        if time.monotonic() >= deadline:
            raise AssertionError("writer did not register")
        time.sleep(0.05)
    capture_status(root, True, mode="replay")
    while not writer.control.enabled:
        if time.monotonic() >= deadline:
            raise AssertionError("writer did not enable")
        time.sleep(0.05)


def check_queue():
    with tempfile.TemporaryDirectory() as d:
        writer = BatchWriter(CaptureConfig(Path(d), (1,), batches=12, max_bytes=192), {}, 0)
        enable(writer)
        for i in range(12):
            writer.submit(
                [writer.control.replay_prefix + f"{i:032x}"],
                [torch.ones(1, 4)],
                1,
                torch.tensor([i]),
                torch.tensor([0]),
                torch.tensor([0, 1]),
                torch.tensor([0]),
                [1],
                prefix=writer.control.replay_prefix,
            )
        writer.close()
        assert (writer.saved, writer.errors, writer.dropped, writer.used) == (12, 0, 0, 0)
        assert len(list(writer.path.glob("*.safetensors"))) == 12

        limited = BatchWriter(CaptureConfig(Path(d), (1,), batches=1, max_bytes=16), {}, 0)
        enable(limited)
        assert not limited.reserve(17, limited.control.replay_prefix)
        assert limited.reserve(16, limited.control.replay_prefix)
        assert not limited.reserve(1, limited.control.replay_prefix)
        limited.release(16)
        limited.close()
        assert limited.dropped == 2
        print("Queue checks PASS")


def main():
    check_queue()
    register = XDSHiddenStates.apply
    cls = model_runner.GPUModelRunner
    methods = ("load_model", "execute_model", "sample_tokens")
    original = [getattr(cls, name) for name in methods]
    path = Path(model_runner.__file__)
    source = path.read_bytes()
    with patch.dict(os.environ, {"VLLM_HS_DIR": ""}):
        register()
    assert original == [getattr(cls, name) for name in methods]
    with patch.dict(os.environ, {"VLLM_HS_DIR": "."}):
        with patch.object(hidden_states_patch, "RUNNER_SHA256", "unsupported"):
            register()
            assert original == [getattr(cls, name) for name in methods]
        with patch.object(cls, "sample_tokens", lambda *_: None) as other_plugin:
            register()
            assert cls.load_model is original[0] and cls.execute_model is original[1]
            assert cls.sample_tokens is other_plugin
        register()
        installed = [getattr(cls, name) for name in methods]
        assert all(new is not old for new, old in zip(installed, original, strict=True))
        register()
        assert installed == [getattr(cls, name) for name in methods]
    assert path.read_bytes() == source
    os.environ.pop("VLLM_HS_DIR", None)
    assert configure(None) is None

    class Target:
        set_aux_hidden_state_layers = SupportsEagle3.set_aux_hidden_state_layers

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        m = Target()
        m.model = EagleModelMixin()
        m.model.decoder_replay_start = 20
        m.model.decoder_replay_layers = NS(replay_batch=None)
        m.set_aux_hidden_state_layers((4, 16))
        r = NS(
            model=m,
            use_pp=False,
            pcp_manager=None,
            dcp_size=1,
            cache_config=NS(kv_sharing_fast_prefill=False),
            is_pooling_model=False,
            model_config=NS(hf_text_config=NS(num_hidden_layers=32), model="tiny"),
            use_aux_hidden_state_outputs=True,
        )
        os.environ.pop("VLLM_HS_LAYERS", None)
        c = Capture(r, root, 0)
        enable(c.writer)
        assert c.all_layers == (4, 8, 16, 26)
        aux = [torch.arange(12, dtype=torch.bfloat16).reshape(6, 2) + i for i in c.all_layers]
        pending, draft = c.split(aux, False)
        assert draft[0] is aux[0] and draft[1] is aux[2]
        assert c.split(aux, True)[0] is None
        prefill_id, decode_id, replay_id = (
            c.writer.control.replay_prefix + f"{i:032x}" for i in range(3)
        )
        b = NS(
            req_ids=[prefill_id, "other"],
            num_tokens=5,
            query_start_loc_np=[0, 3, 5],
            is_prefilling_np=[True, True],
            input_ids=torch.arange(6),
            positions=torch.tensor([0, 1, 2, 0, 1, 0]),
            query_start_loc=torch.tensor([0, 3, 5]),
            prefill_len_np=[2, 2],
        )
        c.submit(b, pending, torch.tensor([1, 0]))
        b.req_ids = [decode_id]
        b.is_prefilling_np = [False]
        b.query_start_loc_np = [0, 1]
        b.num_tokens = 1
        b.query_start_loc = torch.tensor([0, 1])
        b.positions[0] = 2
        b.input_ids[0] = 42
        c.submit(b, pending, torch.tensor([0]))
        b.is_prefilling_np = [True]
        b.req_ids = [prefill_id]
        c.submit(b, pending, torch.tensor([0]))
        b.req_ids = [replay_id]
        c.replay.replay_batch = NS(rows=torch.tensor([], dtype=torch.long))
        c.submit(b, pending, torch.tensor([0]))
        c.close()
        assert c.writer.saved == 3 and c.writer.errors == 0
        out = root / "ok.safetensors"
        assemble(root, [prefill_id], 3, out)
        result = load_file(out)
        assert result["token_ids"].tolist() == [0, 1, 42]
        assert result["hidden_states"].shape == (3, 3, 2)
        assert result["hidden_states"][0, :, 0].tolist() == [8, 16, 26]
        for req in [[replay_id, prefill_id], [decode_id], [prefill_id, "other"]]:
            try:
                assemble(root, req, 3, root / "bad.safetensors")
            except ValueError:
                continue
            raise AssertionError(req)
        os.environ["VLLM_HS_LAYERS"] = "2,12"
        c2 = Capture(r, root, 1)
        assert c2.layers == (2, 12) and c2.split([None] * len(c2.all_layers), False)[0] is None
        os.environ["VLLM_HS_LAYERS"] = "33"
        try:
            Capture(r, root, 1)
        except ValueError:
            print("PASS")
        else:
            raise AssertionError("invalid layer accepted")

    os.environ["VLLM_HS_LAYERS"] = "last:3"
    assert Capture(r, root, 1).layers == (30, 31, 32)
    x = torch.zeros((3, 4))
    pos = torch.arange(3)
    glm = NS(
        is_sequence_parallel=False,
        start_layer=0,
        end_layer=5,
        aux_hidden_state_layers=(1, 3, 5),
        norm=lambda h: h,
        _active_layers=[lambda p, h, *args: (h + 1, None, None, None)] * 5,
    )
    glm._aux_hidden_state = Glm5NextModel._aux_hidden_state.__get__(glm)
    with patch(
        "vllm.models.glm5next.common.model.get_pp_group",
        return_value=NS(is_first_rank=True, is_last_rank=True),
    ):
        _, aux = Glm5NextModel.forward(glm, None, pos, None, x)
        assert [a[0, 0].item() for a in aux] == [1, 3, 5]

    def block(h, *args, capture_previous_aux, **kwargs):
        return h + 1, h, h, h, h, h if capture_previous_aux else None

    ds = NS(
        use_sequence_parallel=False,
        aux_hidden_state_layers=(1, 3),
        layers=[block] * 5,
        _mega_gate_metadata=lambda ids: None,
    )
    by_layer = {}
    DeepseekV4Model._run_layers(ds, range(5), x, pos, None, None, None, None, None, by_layer)
    assert list(by_layer) == [1, 3] and by_layer[3].equal(x + 3)
    print("Native model layer selection PASS")


if __name__ == "__main__":
    main()
