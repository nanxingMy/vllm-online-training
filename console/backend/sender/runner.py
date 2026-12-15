"""Bounded HTTP dispatch with independent operator and automatic holds."""

import json
import logging
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from .client import send
from .export import export


def settle(connect, key, pending, successes, monitor):
    for future in [f for f in pending if f.done()]:
        seq = pending.pop(future)
        try:
            rid, total = future.result()
            if rid in successes:
                raise ValueError("Repeated response ID")
            successes[rid] = total
        except Exception as exc:
            logging.warning("Request %s/%s failed (%s)", key, seq, type(exc).__name__)
            rid, total = None, None
            monitor.backoff()
        with connect() as conn:
            conn.execute("INSERT INTO results VALUES(?,?,?,?,0)", (key, seq, rid, total))
            conn.execute(
                "UPDATE runs SET succeeded=?,failed=failed+? WHERE id=?",
                (len(successes), int(rid is None), key),
            )


def dispatch(connect, service, job, monitor):
    key = job["id"]
    pos = job["first"]
    pending = {}
    successes = {}
    next_send = 0
    previous = None
    with ThreadPoolExecutor(max_workers=job["parallel"]) as pool:
        while True:
            settle(connect, key, pending, successes, monitor)
            with connect() as conn:
                status = conn.execute("SELECT status FROM runs WHERE id=?", (key,)).fetchone()[0]
            if not pending and (pos > job["last"] or status == "stopping"):
                break
            parallel, rate, reason = 0, 0, None
            if status == "running" and pos <= job["last"]:
                sample = monitor.sample()
                parallel, rate = sample.capacity(job["parallel"], job["rate"])
                if not parallel:
                    reason = sample.reason
            can_send = len(pending) < parallel and time.monotonic() >= next_send
            if can_send:
                # Recheck after probing. No database lock is held during network I/O.
                with connect() as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    if (
                        conn.execute("SELECT status FROM runs WHERE id=?", (key,)).fetchone()[0]
                        != "running"
                    ):
                        continue
                    raw = conn.execute(
                        "SELECT chat FROM prompts WHERE dataset=? AND seq=?", (job["dataset"], pos)
                    ).fetchone()[0]
                    if not monitor.fresh(sample):
                        continue
                    pending[pool.submit(send, service, json.loads(raw))] = pos
                    pos += 1
                    next_send = time.monotonic() + (1 / rate if rate else 0)
            state = (pos - job["first"], len(pending), parallel, rate, reason)
            if state != previous:
                with connect() as conn:
                    conn.execute(
                        "UPDATE runs SET sent=?,inflight=?,current_parallel=?,current_rate=?,hold=? WHERE id=?",
                        (*state, key),
                    )
                previous = state
            if can_send:
                continue
            timeout = 0.2
            if len(pending) < parallel:
                timeout = min(timeout, max(0.005, next_send - time.monotonic()))
            if pending:
                wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
            else:
                time.sleep(timeout)
    return successes


def run(connect, root, service, key, monitor):
    def finish(status):
        with connect() as conn:
            conn.execute(
                "UPDATE runs SET status=?,inflight=0,current_parallel=0,current_rate=0,hold=NULL WHERE id=?",
                (status, key),
            )

    try:
        with connect() as conn:
            job = conn.execute("SELECT * FROM runs WHERE id=?", (key,)).fetchone()
        successes = dispatch(connect, service, job, monitor)
        with connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            stopped = (
                conn.execute("SELECT status FROM runs WHERE id=?", (key,)).fetchone()[0]
                == "stopping"
            )
            conn.execute(
                "UPDATE runs SET status='exporting',inflight=0,current_parallel=0,current_rate=0,hold=NULL WHERE id=?",
                (key,),
            )
        saved = export(root, successes)
        with connect() as conn:
            conn.executemany(
                "UPDATE results SET captured=1 WHERE job=? AND rid=?", [(key, rid) for rid in saved]
            )
            conn.execute("UPDATE runs SET captured=? WHERE id=?", (len(saved), key))
        complete = len(saved) == job["last"] - job["first"] + 1
        finish("stopped" if stopped else "done" if complete else "partial")
    except Exception:
        logging.exception("Collection job %s failed", key)
        finish("failed")
