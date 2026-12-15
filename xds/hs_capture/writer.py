"""Bounded CPU staging and asynchronous per-step persistence."""

import atexit
import json
import logging
import queue
import re
import tempfile
import threading
import uuid
from contextlib import suppress
from pathlib import Path

import torch
from safetensors.torch import save_file

from .config import CaptureConfig

log = logging.getLogger(__name__)
MARKED = re.compile(r"(?:chatcmpl-)?hs_[0-9a-f]{32}(?:-[a-zA-Z0-9_-]+)?")


def marked(rid):
    return isinstance(rid, str) and MARKED.fullmatch(rid) is not None


def _log(method, *args):
    with suppress(Exception):
        method(*args)


class BatchWriter:
    CLOSE_TIMEOUT = 1.0
    MAX_FAILURES = 3

    def __init__(self, config: CaptureConfig, metadata: dict[str, str], replay_start: int):
        self.config = config
        self.layers = config.layers
        self.meta = metadata
        self.cut = replay_start
        self.path = config.root / "spool" / uuid.uuid4().hex
        self.q = queue.Queue()
        self.lock = threading.Condition()
        self.inflight = 0
        self.closed = False
        self.disabled = False
        self.failures = 0
        self.used = 0
        self.step = self.dropped = self.errors = self.saved = 0
        self.thread = threading.Thread(target=self.write, daemon=True)
        self.thread.start()
        atexit.register(self.close)

    def fail(self, reason):
        self.errors += 1
        self.failures += 1
        if self.config.overflow == "drop" and self.failures >= self.MAX_FAILURES:
            self.disabled = True
        if self.failures in (1, self.MAX_FAILURES):
            _log(log.exception, "HS %s step=%d disabled=%s", reason, self.step, self.disabled)

    def reserve(self, size: int) -> bool:
        """Online producers never wait on disk, queue capacity or logging under the lock."""
        with self.lock:
            if self.closed or self.disabled or not self.thread.is_alive():
                return False
            if size <= self.config.max_bytes:
                while (
                    self.inflight >= self.config.batches or self.used + size > self.config.max_bytes
                ):
                    if self.config.overflow == "drop":
                        break
                    self.lock.wait()
                    if self.closed:
                        return False
                else:
                    self.inflight += 1
                    self.used += size
                    return True
            self.dropped += 1
        if self.dropped == 1 or self.dropped % 100 == 0:
            _log(log.warning, "HS capacity exceeded step=%d dropped=%d", self.step, self.dropped)
        return False

    def submit(self, ids, states, n, tokens, positions, starts, rejected, lengths, rows=None):
        if (
            self.disabled
            or self.closed
            or not ids
            or (self.config.marked_only and not any(map(marked, ids)))
        ):
            return
        self.step += 1
        if len(states) != len(self.layers) or any(x.ndim != 2 or len(x) < n for x in states):
            raise ValueError("Expected one replicated [tokens,hidden] tensor per layer")
        size = sum(n * x.size(-1) * x.element_size() for x in states)
        if not self.reserve(size):
            return
        try:

            def copy(x):
                return torch.empty_like(
                    x, device="cpu", pin_memory=x.is_cuda, memory_format=torch.contiguous_format
                ).copy_(x, non_blocking=True)

            data = (
                [copy(x[:n]) for x in states],
                copy(tokens[:n]),
                copy(positions[:n]),
                copy(starts[: len(ids) + 1]),
                copy(rejected[: len(ids)]),
                list(map(int, lengths[: len(ids)])),
                copy(rows) if rows is not None else None,
            )
            event = None
            if states[0].is_cuda:
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(states[0].device))
            self.q.put_nowait((size, event, self.step, list(ids), data))
        except Exception:
            self.release(size)
            self.fail("copy failed")

    def release(self, size):
        with self.lock:
            self.used -= size
            self.inflight -= 1
            if self.closed and not self.inflight:
                self.q.put_nowait(None)
            self.lock.notify_all()

    def write(self):
        while (item := self.q.get()) is not None:
            size, event, step, ids, data = item
            try:
                if event is not None:
                    event.synchronize()
                if not self.saved:
                    self.path.mkdir(parents=True, mode=0o700, exist_ok=True)
                self.save(step, ids, *data)
                self.saved += 1
                self.failures = 0
                if self.saved == 1 or self.saved % 1000 == 0:
                    _log(
                        log.warning,
                        "HS %s saved=%d dropped=%d errors=%d",
                        self.path,
                        self.saved,
                        self.dropped,
                        self.errors,
                    )
            except Exception:
                self.fail("write failed")
            finally:
                self.release(size)
                del item, data

    def save(self, step, ids, states, tokens, pos, starts, rejected, lengths, rows):
        ends = starts.tolist()
        if (
            len(ends) != len(ids) + 1
            or len(lengths) != len(ids)
            or ends[0]
            or ends[-1] != len(tokens)
            or len(rejected) != len(ids)
        ):
            raise ValueError("Invalid batch layout")
        offsets = [0]
        keep = []
        selected_ids = []
        selected_lengths = []
        for rid, length, a, b, r in zip(ids, lengths, ends, ends[1:], rejected.tolist()):
            if not 0 <= r <= b - a:
                raise ValueError("Invalid rejected token count")
            if self.config.marked_only and not marked(rid):
                keep.append((a, b))
                continue
            selected_ids.append(rid)
            selected_lengths.append(length)
            if r:
                keep.append((b - r, b))
            offsets.append(offsets[-1] + b - a - r)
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
        out = dict(
            hidden_states=torch.stack([x[idx] for x in states], dim=1),
            token_ids=tokens[idx].long().contiguous(),
            positions=pos[idx].long().contiguous(),
            computed_mask=mask[idx],
            offsets=torch.tensor(offsets),
            prefill_lengths=torch.tensor(selected_lengths),
            layer_ids=torch.tensor(self.layers),
        )
        meta = dict(self.meta, request_ids=json.dumps(selected_ids), step=str(step))
        with tempfile.NamedTemporaryFile(dir=self.path, delete=False) as f:
            tmp = Path(f.name)
        try:
            save_file(out, str(tmp), metadata=meta)
            tmp.replace(self.path / f"{step:012d}.safetensors")
        finally:
            tmp.unlink(missing_ok=True)

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.lock.notify_all()
            if not self.inflight:
                self.q.put_nowait(None)
        # A stalled filesystem or CUDA event must not hold worker shutdown.
        timeout = self.CLOSE_TIMEOUT if self.config.overflow == "drop" else None
        self.thread.join(timeout=timeout)
        atexit.unregister(self.close)
        if self.thread.is_alive():
            _log(log.warning, "HS shutdown timeout; remaining batches may be lost")
