"""Bounded HTTP fan-out with pause, stop and per-request accounting."""

import json
import logging
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from .client import available, send
from .export import export


def run(connect, root, service, key):
    def finish(status):
        with connect() as conn:
            conn.execute("UPDATE runs SET status=? WHERE id=?", (status, key))

    try:
        if not available(service):
            finish("offline")
            return
        with connect() as conn:
            job = conn.execute("SELECT * FROM runs WHERE id=?", (key,)).fetchone()
        pos = job["first"]
        pending = {}
        successes = {}
        next_send = 0
        with ThreadPoolExecutor(max_workers=job["parallel"]) as pool:
            while True:
                with connect() as conn:
                    status = conn.execute("SELECT status FROM runs WHERE id=?", (key,)).fetchone()[
                        0
                    ]
                    previous_pos = pos
                    while (
                        status == "running"
                        and pos <= job["last"]
                        and len(pending) < job["parallel"]
                        and time.monotonic() >= next_send
                    ):
                        raw = conn.execute(
                            "SELECT chat FROM prompts WHERE dataset=? AND seq=?",
                            (job["dataset"], pos),
                        ).fetchone()[0]
                        pending[pool.submit(send, service, json.loads(raw))] = pos
                        pos += 1
                        if job["rate"]:
                            next_send = time.monotonic() + 1 / job["rate"]
                    if previous_pos != pos:
                        conn.execute("UPDATE runs SET sent=? WHERE id=?", (pos - job["first"], key))
                if not pending and (pos > job["last"] or status == "stopping"):
                    break
                timeout = (
                    min(0.2, max(0.005, next_send - time.monotonic()))
                    if len(pending) < job["parallel"] and status == "running" and pos <= job["last"]
                    else 0.2
                )
                if not pending:
                    time.sleep(timeout)
                    continue
                for future in wait(pending, timeout=timeout, return_when=FIRST_COMPLETED).done:
                    seq = pending.pop(future)
                    try:
                        rid, total = future.result()
                        if rid in successes:
                            raise ValueError("Repeated response ID")
                        successes[rid] = total
                    except Exception as exc:
                        logging.warning("Request %s/%s failed (%s)", key, seq, type(exc).__name__)
                        rid, total = None, None
                    with connect() as conn:
                        conn.execute(
                            "INSERT INTO results VALUES(?,?,?,?,0)", (key, seq, rid, total)
                        )
                        conn.execute(
                            "UPDATE runs SET succeeded=?, failed=failed+? WHERE id=?",
                            (len(successes), int(rid is None), key),
                        )
        with connect() as conn:
            stopped = (
                conn.execute("SELECT status FROM runs WHERE id=?", (key,)).fetchone()[0]
                == "stopping"
            )
            conn.execute("UPDATE runs SET status='exporting' WHERE id=?", (key,))
        saved = export(root, successes)
        with connect() as conn:
            conn.executemany(
                "UPDATE results SET captured=1 WHERE job=? AND rid=?", [(key, rid) for rid in saved]
            )
            conn.execute("UPDATE runs SET captured=? WHERE id=?", (len(saved), key))
        finish(
            "stopped"
            if stopped
            else "done"
            if len(saved) == job["last"] - job["first"] + 1
            else "partial"
        )
    except Exception:
        logging.exception("Collection job %s failed", key)
        finish("failed")
