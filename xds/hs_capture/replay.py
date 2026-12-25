"""One-shot shared-storage dispatch to an existing Prefill engine."""

import asyncio
import json
import logging
import os
import re
import threading
import time
import uuid

from .control import _command, _write

LEASE_SECONDS = 3.0

log = logging.getLogger(__name__)


def claim(root, model, version):
    directory = root / "replay"
    pending = directory / "pending.json"
    if not pending.exists():
        return None
    claimed = directory / (uuid.uuid4().hex + ".claim")
    try:
        os.rename(pending, claimed)
    except FileNotFoundError:
        return None
    try:
        job = json.loads(claimed.read_text())
        key = job["key"]
        if not re.fullmatch("[a-f0-9]{32}", key):
            return None
        record = json.loads((root / "dataset" / (key + ".json")).read_text())
        command = _command(root / ".hs-control")
        if (
            job.get("protocol") != 2
            or not command["enabled"]
            or command.get("mode") != "replay"
            or command["generation"] != job["generation"]
            or record["model"] != model
            or record["version"] != version
            or not re.fullmatch("[a-f0-9]{32}", job["attempt"])
            or not 0 < job["expires"] - time.time() <= 5
        ):
            return None
        return job, record["prompt_token_ids"] + record["output_token_ids"]
    finally:
        claimed.unlink(missing_ok=True)


async def generate(engine, job, tokens):
    from vllm import SamplingParams

    config = engine._vllm_config.model_config
    vocab = config.get_vocab_size()
    if not 0 < len(tokens) < config.max_model_len or any(
        type(t) is not int or not 0 <= t < vocab for t in tokens
    ):
        raise ValueError("Invalid replay sequence")
    rid = f"hsr_{job['generation']}_{job['attempt']}"
    prompt = dict(prompt_token_ids=tokens, cache_salt=rid)
    params = SamplingParams(
        max_tokens=1, temperature=0, detokenize=False, extra_args={"hs_replay": rid}
    )
    async for result in engine.engine.generate(prompt, params, rid):
        if result.finished:
            break
    else:
        raise RuntimeError("Replay did not finish")


def lease_valid(root, job):
    path = root / "replay" / (job["attempt"] + ".lease")
    try:
        lease = json.loads(path.read_text())
        command = _command(root / ".hs-control")
        return (
            command["enabled"]
            and command.get("mode") == "replay"
            and command["generation"] == lease["generation"] == job["generation"]
            and 0 < lease["until"] - time.time() <= LEASE_SECONDS
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


async def guarded_generate(engine, root, job, tokens):
    """Cancel only our own generator. AsyncLLM aborts its internal ID on cancellation."""
    rid = f"hsr_{job['generation']}_{job['attempt']}"
    processor = engine.engine.output_processor

    async def permitted():
        return await asyncio.wait_for(asyncio.to_thread(lease_valid, root, job), 0.5)

    if not await permitted() or processor.external_req_ids:
        return False
    task = asyncio.create_task(generate(engine, job, tokens))
    try:
        while not task.done():
            if any(other != rid for other in processor.external_req_ids):
                return False
            if not await permitted():
                return False
            await asyncio.wait([task], timeout=0.1)
        await task
        return True
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def start_consumer(engine, root, version):
    loop = asyncio.get_running_loop()

    def consume():
        while not loop.is_closed():
            time.sleep(0.5)
            try:
                item = claim(root, engine.model_name, version)
                if item is None:
                    continue
                job, tokens = item
                ok = False
                cancelled = False
                try:
                    ok = asyncio.run_coroutine_threadsafe(
                        guarded_generate(engine, root, job, tokens), loop
                    ).result()
                    cancelled = not ok
                finally:
                    _write(
                        root / "replay" / (job["attempt"] + ".done"),
                        {"ok": ok, "cancelled": cancelled},
                    )
            except Exception:
                log.exception("Skipping Prefill replay")
                time.sleep(5)

    threading.Thread(target=consume, daemon=True).start()
