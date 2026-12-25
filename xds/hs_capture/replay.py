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
            not command["enabled"]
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
    params = SamplingParams(max_tokens=1, temperature=0, detokenize=False)
    async for result in engine.engine.generate(prompt, params, rid):
        if result.finished:
            break
    else:
        raise RuntimeError("Replay did not finish")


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
                try:
                    asyncio.run_coroutine_threadsafe(generate(engine, job, tokens), loop).result()
                    ok = True
                finally:
                    _write(root / "replay" / (job["attempt"] + ".done"), {"ok": ok})
            except Exception:
                log.exception("Skipping Prefill replay")
                time.sleep(5)

    threading.Thread(target=consume, daemon=True).start()
