"""Online native aux capture for the pinned XDS GPU runner."""
import atexit
import json
import logging
import os
import queue
import socket
import tempfile
import threading
import uuid
from pathlib import Path

import torch
from safetensors.torch import save_file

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
        parent = (model.get_language_model() if hasattr(model, "get_language_model")
                  else getattr(model, "language_model", model))
        holder = getattr(parent, "model", parent)
        n = runner.model_config.hf_text_config.num_hidden_layers
        spec = os.getenv("VLLM_HS_LAYERS", "8,16,26")
        if spec.startswith("last:"):
            count = int(spec[5:])
            if not 1 <= count <= n:
                raise ValueError(f"VLLM_HS_LAYERS=last:N requires 1 <= N <= {n}")
            layers = tuple(range(n-count+1, n+1))
        else:
            layers = tuple(sorted(int(i) for i in spec.split(",")))
        if len(set(layers)) != len(layers) or not 1 <= layers[0] <= layers[-1] <= n:
            raise ValueError(f"VLLM_HS_LAYERS must be unique indices in 1..{n}")
        original = tuple(holder.aux_hidden_state_layers)
        if runner.use_aux_hidden_state_outputs and not original:
            raise RuntimeError("Cannot identify speculator aux layers")
        self.all_layers = tuple(sorted(set(original).union(layers)))
        self.layers = layers
        self.original = original
        self.rank = rank
        self.cut = getattr(holder, "decoder_replay_start", n+1)
        self.replay = getattr(holder, "decoder_replay_layers", None)
        model.set_aux_hidden_state_layers(self.all_layers)
        if tuple(holder.aux_hidden_state_layers) != self.all_layers:
            raise RuntimeError("Model did not enable requested aux layers")
        runner.use_aux_hidden_state_outputs = True
        self.meta = dict(schema="xds-hs-1", model=str(runner.model_config.model),
                         architecture=type(model).__name__, host=socket.gethostname(),
                         layers=json.dumps(layers), tp_rank=str(rank))
        log.warning("HS enabled %s original=%s dir=%s", self.meta, original, root)
        if rank:
            return
        self.path = root / "spool" / uuid.uuid4().hex
        self.path.mkdir(parents=True, mode=0o700)
        self.q = queue.Queue(maxsize=16)
        self.slots = threading.BoundedSemaphore(16)
        self.lock = threading.Lock()
        self.used = 0
        self.step = self.dropped = self.errors = self.saved = 0
        self.thread = threading.Thread(target=self.write, daemon=True)
        self.thread.start()
        atexit.register(self.close)

    def split(self, aux, dummy):
        if len(aux) != len(self.all_layers):
            raise RuntimeError("Unexpected native aux layer count")
        by_id = dict(zip(self.all_layers, aux))
        pending = None if dummy or self.rank else [by_id[i] for i in self.layers]
        return pending, [by_id[i] for i in self.original] or None

    def submit(self, batch, states, rejected):
        ids = list(batch.req_ids)
        if not ids:
            return
        self.step += 1
        n = batch.num_tokens
        size = sum(n * x.size(-1) * x.element_size() for x in states)
        with self.lock:
            if self.used + size > 2**31 or not self.slots.acquire(False):
                self.dropped += 1
                if self.dropped == 1 or self.dropped % 100 == 0:
                    log.warning("HS queue full step=%d dropped=%d", self.step, self.dropped)
                return
            self.used += size
        try:
            def copy(x):
                return torch.empty_like(x, device="cpu", pin_memory=x.is_cuda,
                                        memory_format=torch.contiguous_format).copy_(
                                            x, non_blocking=True)
            if any(x.ndim != 2 or len(x) < n for x in states):
                raise ValueError("Expected replicated [tokens, hidden] aux")
            replay = getattr(self.replay, "replay_batch", None)
            data = ([copy(x[:n]) for x in states], copy(batch.input_ids[:n]),
                    copy(batch.positions[:n]), copy(batch.query_start_loc[:len(ids)+1]),
                    copy(rejected[:len(ids)]), list(map(int, batch.prefill_len_np[:len(ids)])),
                    copy(replay.rows) if replay is not None else None)
            event = None
            if states[0].is_cuda:
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(states[0].device))
            self.q.put_nowait((size, event, self.step, ids, data))
        except Exception:
            self.release(size)
            self.errors += 1
            log.exception("HS copy failed step=%d", self.step)

    def release(self, size):
        with self.lock:
            self.used -= size
            self.slots.release()

    def write(self):
        while (item := self.q.get()) is not None:
            size, event, step, ids, data = item
            try:
                if event is not None:
                    event.synchronize()
                self.save(step, ids, *data)
                self.saved += 1
                if self.saved == 1 or self.saved % 1000 == 0:
                    log.warning("HS %s saved=%d dropped=%d errors=%d",
                                self.path, self.saved, self.dropped, self.errors)
            except Exception:
                self.errors += 1
                log.exception("HS write failed step=%d", step)
            finally:
                self.release(size)
                del item, data

    def save(self, step, ids, states, tokens, pos, starts, rejected, lengths, rows):
        ends = starts.tolist()
        if ends[0] or ends[-1] != len(tokens) or len(rejected) != len(ids):
            raise ValueError("Invalid batch layout")
        offsets = [0]
        keep = []
        for a, b, r in zip(ends, ends[1:], rejected.tolist()):
            if not 0 <= r <= b-a:
                raise ValueError("Invalid rejected token count")
            if r:
                keep.append((b-r,b))
            offsets.append(offsets[-1]+b-a-r)
        idx = slice(None)
        if keep:
            valid_rows = torch.ones(len(tokens), dtype=torch.bool)
            for lo, hi in keep:
                valid_rows[lo:hi] = False
            idx = valid_rows
        mask = torch.ones((len(tokens), len(states)), dtype=torch.bool)
        if rows is not None:
            valid = torch.zeros(len(tokens), dtype=torch.bool)
            valid[rows.long()] = True
            for i, layer in enumerate(self.layers):
                if layer >= self.cut:
                    mask[:, i] = valid
        out = dict(hidden_states=torch.stack([x[idx] for x in states], dim=1),
                   token_ids=tokens[idx].long().contiguous(), positions=pos[idx].long().contiguous(),
                   computed_mask=mask[idx], offsets=torch.tensor(offsets),
                   prefill_lengths=torch.tensor(lengths), layer_ids=torch.tensor(self.layers))
        meta = dict(self.meta, request_ids=json.dumps(ids), step=str(step))
        with tempfile.NamedTemporaryFile(dir=self.path, delete=False) as f:
            tmp = Path(f.name)
        try:
            save_file(out, str(tmp), metadata=meta)
            tmp.replace(self.path / f"{step:012d}.safetensors")
        finally:
            tmp.unlink(missing_ok=True)

    def close(self):
        if self.thread.is_alive():
            self.q.put(None)
            self.thread.join()
