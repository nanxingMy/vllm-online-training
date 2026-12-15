"""vLLM GPUModelRunner adapter for native auxiliary outputs."""

import json
import logging
import os
import socket
from pathlib import Path

from hs_capture.config import CaptureConfig
from hs_capture.writer import BatchWriter

log = logging.getLogger("xds_hs")


class RestoreError(RuntimeError):
    """The original model configuration could not be restored safely."""


def configure(runner):
    root = os.getenv("VLLM_HS_DIR")
    if not root:
        return None
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return Capture(runner, Path(root), get_tensor_model_parallel_rank())
    except RestoreError:
        raise
    except Exception:
        log.exception("HS disabled: initialization failed")
        return None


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
        previous = tuple(holder.aux_hidden_state_layers or ())
        original = previous if runner.use_aux_hidden_state_outputs else ()
        if runner.use_aux_hidden_state_outputs and not original:
            raise RuntimeError("Cannot identify speculator aux layers")
        self.all_layers = tuple(sorted(set(original).union(layers)))
        self.layers = layers
        self.original = original
        self.rank = rank
        self.cut = getattr(holder, "decoder_replay_start", n + 1)
        self.replay = getattr(holder, "decoder_replay_layers", None)
        self.meta = dict(
            schema="xds-hs-1",
            model=str(runner.model_config.model),
            architecture=type(model).__name__,
            host=socket.gethostname(),
            layers=json.dumps(layers),
            tp_rank=str(rank),
        )
        self.writer = None
        if previous != self.all_layers:
            try:
                model.set_aux_hidden_state_layers(self.all_layers)
                if tuple(holder.aux_hidden_state_layers) != self.all_layers:
                    raise ValueError("Model did not enable requested aux layers")
            except Exception:
                try:
                    if tuple(holder.aux_hidden_state_layers or ()) != previous:
                        model.set_aux_hidden_state_layers(previous)
                    if tuple(holder.aux_hidden_state_layers or ()) != previous:
                        raise RestoreError("Unexpected restored layers")
                except Exception as exc:
                    raise RestoreError("Cannot restore original auxiliary layers") from exc
                raise
        runner.use_aux_hidden_state_outputs = True
        log.warning("HS enabled %s original=%s dir=%s", self.meta, original, root)
        # Keep the same native output layout on every TP rank even if storage fails.
        if not rank:
            try:
                self.writer = BatchWriter(config, self.meta, self.cut)
            except Exception:
                log.exception("HS writer unavailable; preserving native output routing")

    def split(self, aux, dummy):
        if aux is None or len(aux) != len(self.all_layers):
            if not self.original:
                return None, None
            raise RuntimeError("Cannot safely identify the speculator auxiliary layers")
        by_id = dict(zip(self.all_layers, aux))
        pending = None if dummy or self.writer is None else [by_id[i] for i in self.layers]
        return pending, [by_id[i] for i in self.original] or None

    def submit(self, batch, states, rejected):
        if self.writer is None:
            return
        try:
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
        except Exception:
            self.writer.errors += 1
            if self.writer.errors == 1 or self.writer.errors % 100 == 0:
                log.exception("HS skipped batch; inference continues")

    def close(self):
        if self.writer is not None:
            self.writer.close()
