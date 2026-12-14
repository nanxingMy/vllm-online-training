"""Index the shared spool once per pass, independent of the number of requests."""

import json
import logging
import time
from collections import defaultdict

from safetensors import safe_open


def export(root, requests, delay=2):
    if not requests:
        return set()
    from tools.assemble import assemble

    verified = root / "verified"
    verified.mkdir(exist_ok=True)
    spool = root / "spool"
    saved = set()
    for attempt in range(2):
        if attempt:
            time.sleep(delay)
        paths = defaultdict(set)
        for path in spool.glob("*/*.safetensors"):
            try:
                with safe_open(path, framework="np") as file:
                    meta = file.metadata() or {}
                    if meta.get("schema") != "xds-hs-1":
                        continue
                    for worker in json.loads(meta["request_ids"]):
                        prefix = worker
                        while prefix:
                            if prefix in requests and prefix not in saved:
                                paths[prefix].add(path)
                            prefix = prefix.rpartition("-")[0]
            except Exception:
                logging.exception("Cannot read %s", path)
        for rid, parts in paths.items():
            dest = verified / (rid + ".safetensors")
            if dest.exists():
                continue
            try:
                assemble(spool, [], requests[rid] - 1, dest, response_id=rid, paths=sorted(parts))
                saved.add(rid)
            except Exception:
                if attempt:
                    logging.exception("Incomplete request %s", rid)
        if len(saved) == len(requests):
            break
    return saved
