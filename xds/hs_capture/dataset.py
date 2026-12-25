"""Record final text completions without reading GPU tensors or waiting for storage."""

import logging
import os
import queue
import threading
import time
import uuid
from pathlib import Path

from .control import WorkerControl, _write

log = logging.getLogger(__name__)


class DatasetWriter:
    def __init__(self, root, model, version):
        self.root = root / "dataset"
        self.model = model
        self.version = version
        self.queue = queue.Queue(maxsize=32)
        self.lock = threading.Lock()
        self.inflight = 0
        self.closed = self.disabled = False
        self.control = WorkerControl(root, self, dataset=True)
        threading.Thread(target=self.write, daemon=True).start()

    def observe(self, source, task, params):
        if not self.control.enabled or params.n != 1:
            return source
        return self.record(source, task, params.output_kind.name == "DELTA")

    async def record(self, source, task, delta):
        output = []
        async for result in source:
            if output is not None:
                try:
                    if not self.control.enabled or len(result.outputs) != 1:
                        output = None
                    else:
                        choice = result.outputs[0]
                        if delta:
                            output.extend(choice.token_ids)
                        if result.finished and choice.finish_reason in ("stop", "length"):
                            self.submit(
                                task.task_id,
                                task.request.prompt_token_ids,
                                output if delta else choice.token_ids,
                                choice.finish_reason,
                            )
                except Exception:
                    output = None
                    log.exception("Skipping dataset observation")
            yield result

    def submit(self, rid, prompt, response, finish):
        if not prompt or not response:
            return
        with self.lock:
            if not self.control.enabled or self.queue.full():
                return
            self.queue.put_nowait(
                dict(
                    request_id=rid,
                    model=self.model,
                    version=self.version,
                    timestamp=time.time(),
                    finish_reason=finish,
                    prompt_token_ids=list(prompt),
                    output_token_ids=list(response),
                )
            )
            self.inflight += 1

    def write(self):
        while True:
            record = self.queue.get()
            try:
                self.root.mkdir(mode=0o700, exist_ok=True)
                key = uuid.uuid4().hex
                _write(self.root / (key + ".json"), record, permissions=0o600)
            except Exception:
                log.exception("Cannot persist token dataset")
            finally:
                with self.lock:
                    self.inflight -= 1


def attach(actor):
    directory = os.getenv("VLLM_HS_DIR")
    if not directory:
        return
    root = Path(directory)
    engine = actor._vllm_engine
    version = Path(engine.model_dir).name
    if not actor._is_prefill:
        actor._openai_serving_chat.hs_dataset = DatasetWriter(root, engine.model_name, version)
    if not actor._is_decode:
        from .replay import start_consumer

        start_consumer(engine, root, version)
    # The XDS instant endpoint does not expose per-engine KV usage.
    threading.Thread(target=_report_load, args=(root, engine), daemon=True).start()


def _report_load(root, engine):
    from .control import _command

    directory = root / ".hs-control"
    path = directory / (uuid.uuid4().hex + ".load")
    while True:
        time.sleep(0.5)
        try:
            command = _command(directory)
            if not command["enabled"] or command.get("mode") != "replay":
                continue
            stats = engine._logger_holder.instance.last_scheduler_stats
            requests = engine.engine.output_processor.external_req_ids.copy()
            prefix = "hsr_" + command["generation"] + "_"
            replay = sum(key.startswith(prefix) for key in requests)
            _write(
                path,
                dict(
                    generation=command["generation"],
                    timestamp=time.time(),
                    running=len(requests) - replay,
                    waiting=max(
                        0, stats.num_waiting_reqs + stats.num_skipped_waiting_reqs - replay
                    ),
                    kv_pct=float(stats.kv_cache_usage) * 100,
                ),
                permissions=0o600,
            )
        except Exception:
            # Missing or stale snapshots must block admission without affecting inference.
            time.sleep(1)
