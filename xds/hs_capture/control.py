"""Runtime capture control for the workers sharing one instance's output directory."""

import fcntl
import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path

POLL = 0.5
LEASE = 5.0


def _write(path, value):
    temp = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False)
    try:
        with temp:
            # The private control directory limits access. Some NFS servers ignore
            # setgid inheritance when root workers publish heartbeats for a non-root FE.
            os.fchmod(temp.fileno(), 0o644)
            json.dump(value, temp)
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def _command(directory):
    try:
        command = json.loads((directory / "command.json").read_text())
    except FileNotFoundError:
        return {"generation": "", "targets": [], "enabled": False}
    if (
        not isinstance(command["generation"], str)
        or not isinstance(command["targets"], list)
        or type(command["enabled"]) is not bool
        or not all(isinstance(worker, str) for worker in command["targets"])
    ):
        raise ValueError("Invalid capture command")
    return command


def capture_status(root, enable=None):
    """Publish a command atomically and report acknowledgements from live writers."""
    directory = Path(root) / ".hs-control"
    directory.mkdir(mode=0o770, exist_ok=True)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        workers = {}
        expired = {}
        for path in directory.glob("*.worker"):
            try:
                with path.open() as f:
                    if 0 <= time.time() - os.fstat(f.fileno()).st_mtime < LEASE:
                        workers[path.stem] = json.load(f)
                    else:
                        expired[path.stem] = json.load(f)
            except FileNotFoundError:
                continue
        command = _command(directory)
        if enable is True and (not workers or any(w["failed"] for w in workers.values())):
            raise ValueError("Capture workers unavailable")
        if enable is not None:
            targets = sorted(workers) if enable else command["targets"]
            if command["enabled"] != enable or command["targets"] != targets:
                command = {"generation": uuid.uuid4().hex, "targets": targets, "enabled": enable}
                _write(directory / "command.json", command)
        targets = set(command["targets"])
        desired = command["enabled"]
        if (
            workers
            and targets.isdisjoint(workers)
            and all(not w["enabled"] for w in workers.values())
        ):
            # A new model process starts closed even if its predecessor was enabled.
            targets.clear()
            desired = False
        missing = targets - workers.keys()
        if not desired:
            # A stopped worker may be gone by the next status query.
            missing = {
                key
                for key in missing
                if key in expired
                and (expired[key]["enabled"] or expired[key]["generation"] != command["generation"])
            }
        confirmed = sum(
            w["generation"] == command["generation"] and w["enabled"] == desired
            for w in workers.values()
        )
        if not workers or any(w["failed"] for w in workers.values()):
            state = "unavailable"
        elif missing or (desired and targets != workers.keys()):
            state = "partial"
        elif confirmed != len(workers):
            state = "starting" if desired else "stopping"
        else:
            state = "enabled" if desired else "disabled"
        return dict(
            state=state,
            workers=len(workers),
            confirmed=confirmed,
            generation=command["generation"],
            missing=len(missing),
        )


class WorkerControl:
    """Only the background thread touches shared storage. A stalled read expires locally."""

    def __init__(self, root, writer):
        self.directory = root / ".hs-control"
        self.identity = uuid.uuid4().hex
        self.writer = writer
        self.until = 0.0
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    @property
    def enabled(self):
        return time.monotonic() < self.until

    def run(self):
        path = self.directory / (self.identity + ".worker")
        last_report = None
        heartbeat = 0.0
        try:
            while not self.done.is_set():
                start = time.monotonic()
                try:
                    self.directory.mkdir(mode=0o770, parents=True, exist_ok=True)
                    command = _command(self.directory)
                    with self.writer.lock:
                        enabled = (
                            command["enabled"]
                            and self.identity in command["targets"]
                            and not self.writer.disabled
                            and not self.writer.closed
                        )
                        self.until = start + LEASE if enabled else 0.0
                        drained = self.writer.inflight == 0
                    # Stop is acknowledged after all admitted batches have finished writing.
                    generation = command["generation"] if enabled or drained else None
                    report = dict(
                        generation=generation, enabled=enabled, failed=self.writer.disabled
                    )
                    if report != last_report or start >= heartbeat:
                        _write(path, report)
                        last_report = report
                        heartbeat = start + LEASE / 3
                except (OSError, ValueError, KeyError, TypeError):
                    self.until = 0.0
                    last_report = None
                self.done.wait(POLL)
        finally:
            self.until = 0.0
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    def close(self):
        self.done.set()
        self.until = 0.0
