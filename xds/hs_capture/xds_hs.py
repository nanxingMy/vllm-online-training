"""vLLM GPUModelRunner adapter for native auxiliary outputs."""

import json
import logging
import os
import re
import socket
from contextlib import suppress
from pathlib import Path

from .config import CaptureConfig
from .writer import BatchWriter

log = logging.getLogger("xds_hs")


def _report(message):
    # Logging handlers are optional too, including during worker shutdown.
    with suppress(Exception):
        log.exception(message)


def configure(runner):
    root = os.getenv("VLLM_HS_DIR")
    if not root:
        return None
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return Capture(runner, Path(root), get_tensor_model_parallel_rank())
    except Exception:
        _report("HS disabled: initialization failed")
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
        old_layers = holder.aux_hidden_state_layers
        previous = tuple(old_layers or ())
        old_flag = runner.use_aux_hidden_state_outputs
        original = previous if runner.use_aux_hidden_state_outputs else ()
        if runner.use_aux_hidden_state_outputs and not original:
            raise RuntimeError("Cannot identify speculator aux layers")
        self.all_layers = tuple(sorted(set(original).union(layers)))
        self.layers = layers
        self.replay = getattr(holder, "decoder_replay_layers", None)
        self.writer = None
        self.draft_indices = tuple(self.all_layers.index(i) for i in original)
        self.capture_indices = tuple(self.all_layers.index(i) for i in layers)
        self.disabled = False
        try:
            if previous != self.all_layers:
                model.set_aux_hidden_state_layers(self.all_layers)
                if tuple(holder.aux_hidden_state_layers) != self.all_layers:
                    raise ValueError("Model did not enable requested aux layers")
            runner.use_aux_hidden_state_outputs = True
        except Exception:
            # Some model setters mutate the holder before raising. Restore both
            # pieces of native state, even when the setter also rejects rollback.
            with suppress(Exception):
                runner.use_aux_hidden_state_outputs = old_flag
            try:
                if tuple(holder.aux_hidden_state_layers or ()) != previous:
                    model.set_aux_hidden_state_layers(previous)
                if tuple(holder.aux_hidden_state_layers or ()) != previous:
                    raise ValueError("Unexpected restored layers")
            except Exception:
                holder.aux_hidden_state_layers = (
                    list(previous) if isinstance(old_layers, list) else old_layers
                )
            raise

        # The native route must survive every subsequent capture-side failure.
        if not rank:
            try:
                metadata = dict(
                    schema="xds-hs-1",
                    model=str(runner.model_config.model),
                    architecture=type(model).__name__,
                    host=socket.gethostname(),
                    layers=json.dumps(layers),
                    tp_rank=str(rank),
                )
                replay_start = getattr(holder, "decoder_replay_start", n + 1)
                self.writer = BatchWriter(config, metadata, replay_start)
            except Exception:
                _report("HS writer unavailable; preserving native output routing")
        with suppress(Exception):
            log.warning("HS configured layers=%s original=%s", layers, original)

    def disable(self, reason):
        if not self.disabled:
            self.disabled = True
            if self.writer is not None:
                self.writer.disabled = True
            _report(reason)

    def draft(self, aux):
        """Route native outputs even when the writer is permanently disabled."""
        if not self.draft_indices:
            return None
        if type(aux) in (list, tuple) and len(aux) == len(self.all_layers):
            return [aux[i] for i in self.draft_indices]
        # A backend returning only its native outputs needs no remapping.
        return aux

    def split(self, aux, dummy):
        return self.select(aux, dummy), self.draft(aux)

    def select(self, aux, dummy):
        if (
            dummy
            or self.disabled
            or self.writer is None
            or self.writer.disabled
            or not self.writer.control.enabled
        ):
            return None
        try:
            if not isinstance(aux, (list, tuple)) or len(aux) != len(self.all_layers):
                raise ValueError("Unexpected auxiliary layer layout")
            return [aux[i] for i in self.capture_indices]
        except Exception:
            self.disable("HS disabled: cannot select capture layers")
            return None

    def submit(self, batch, states, rejected):
        if self.disabled or self.writer is None:
            return
        try:
            replay = getattr(self.replay, "replay_batch", None)
            prefix = self.writer.control.replay_prefix
            if not prefix:
                return
            # Slice on CPU batch boundaries before submitting any device copies.
            for i, rid in enumerate(batch.req_ids):
                if not rid.startswith(prefix) or not batch.is_prefilling_np[i]:
                    continue
                a, b = map(int, batch.query_start_loc_np[i : i + 2])
                self.writer.submit(
                    [rid],
                    [layer[a:b] for layer in states],
                    b - a,
                    batch.input_ids[a:b],
                    batch.positions[a:b],
                    batch.query_start_loc[i : i + 2] - a,
                    rejected[i : i + 1],
                    batch.prefill_len_np[i : i + 1],
                    replay.rows if replay is not None else None,
                    row_offset=a,
                    prefix=prefix,
                )
        except Exception:
            self.writer.fail("skipped batch")

    def close(self):
        if self.writer is not None:
            self.writer.close()


def enable_replay_rows(state):
    """Opt in per request after native slot initialization, on every TP rank."""
    if type(state).__module__ != "vllm.models.deepseek_v41.nvidia.model_state":
        return
    if getattr(state, "decoder_replay_layers", None) is None:
        return
    native = state.add_request

    def add_request(req_index, new_req_data):
        result = native(req_index, new_req_data)
        # Native add_request resets the flag on slot reuse. Never clear native flags.
        try:
            rid = new_req_data.req_id
            if rid.startswith("hsr_"):
                marker = (new_req_data.sampling_params.extra_args or {}).get("hs_replay")
                if (
                    isinstance(marker, str)
                    and re.fullmatch(r"hsr_[0-9a-f]{32}_[0-9a-f]{32}", marker)
                    and (rid == marker or rid.startswith(marker + "-"))
                ):
                    state._keeps_rows_np[req_index] = True
        except Exception:
            pass  # Incompatible optional metadata must not fail a native request.
        return result

    state.add_request = add_request
