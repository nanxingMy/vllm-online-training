"""vLLM GPUModelRunner adapter for native auxiliary outputs."""

import json
import logging
import os
import socket
from pathlib import Path

from hs_capture.config import CaptureConfig
from hs_capture.writer import BatchWriter

log = logging.getLogger("xds_hs")


def configure(runner):
    root = os.getenv("VLLM_HS_DIR")
    if not root:
        return None
    from vllm.distributed import get_tensor_model_parallel_rank

    return Capture(runner, Path(root), get_tensor_model_parallel_rank())


class Capture:
    def __init__(self, runner, root, rank):
        if not root.is_absolute():
            raise ValueError("VLLM_HS_DIR must be absolute")
        if runner.use_pp or runner.pcp_manager is not None or runner.dcp_size != 1:
            raise ValueError("HS requires PP=PCP=DCP=1")
        if runner.cache_config.kv_sharing_fast_prefill or runner.is_pooling_model:
            raise ValueError("HS requires generation without fast KV sharing")
        model = runner.model
        parent = (
            model.get_language_model()
            if hasattr(model, "get_language_model")
            else getattr(model, "language_model", model)
        )
        holder = getattr(parent, "model", parent)
        n = runner.model_config.hf_text_config.num_hidden_layers
        config = CaptureConfig.from_env(root, n)
        layers = config.layers
        if not callable(getattr(model, "set_aux_hidden_state_layers", None)) or not hasattr(
            holder, "aux_hidden_state_layers"
        ):
            raise ValueError(f"{type(model).__name__} must support native auxiliary layers")
        original = tuple(holder.aux_hidden_state_layers)
        if runner.use_aux_hidden_state_outputs and not original:
            raise RuntimeError("Cannot identify speculator aux layers")
        self.all_layers = tuple(sorted(set(original).union(layers)))
        self.layers = layers
        self.original = original
        self.rank = rank
        self.cut = getattr(holder, "decoder_replay_start", n + 1)
        self.replay = getattr(holder, "decoder_replay_layers", None)
        model.set_aux_hidden_state_layers(self.all_layers)
        if tuple(holder.aux_hidden_state_layers) != self.all_layers:
            raise RuntimeError("Model did not enable requested aux layers")
        runner.use_aux_hidden_state_outputs = True
        self.meta = dict(
            schema="xds-hs-1",
            model=str(runner.model_config.model),
            architecture=type(model).__name__,
            host=socket.gethostname(),
            layers=json.dumps(layers),
            tp_rank=str(rank),
        )
        log.warning("HS enabled %s original=%s dir=%s", self.meta, original, root)
        self.writer = None if rank else BatchWriter(config, self.meta, self.cut)

    def split(self, aux, dummy):
        if len(aux) != len(self.all_layers):
            raise RuntimeError("Unexpected native aux layer count")
        by_id = dict(zip(self.all_layers, aux))
        pending = None if dummy or self.rank else [by_id[i] for i in self.layers]
        return pending, [by_id[i] for i in self.original] or None

    def submit(self, batch, states, rejected):
        if self.writer is None:
            return
        replay = getattr(self.replay, "replay_batch", None)
        self.writer.submit(
            list(batch.req_ids),
            states,
            batch.num_tokens,
            batch.input_ids,
            batch.positions,
            batch.query_start_loc,
            rejected,
            batch.prefill_len_np,
            replay.rows if replay is not None else None,
        )

    def close(self):
        if self.writer is not None:
            self.writer.close()
