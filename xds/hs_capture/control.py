"""Runtime capture control for the workers sharing one instance's output directory."""

import fcntl
import json
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path

POLL = 0.5
LEASE = 5.0


class ReplayConfigurationError(ValueError):
    """No unambiguous capture configuration is available for this round."""


def _write(path, value, *, permissions=0o644):
    temp = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False)
    try:
        with temp:
            # The private control directory limits access. Some NFS servers ignore
            # setgid inheritance when root workers publish heartbeats for a non-root FE.
            os.fchmod(temp.fileno(), permissions)
            json.dump(value, temp)
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def _command(directory, *, dataset=False):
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
    # Workers may encounter a command left by an older frontend during upgrades.
    if not dataset and (
        command.get("mode") != "replay" or not re.fullmatch("[a-f0-9]{32}", command["generation"])
    ):
        command["enabled"] = False
    return command


def capture_status(root, enable=None, *, mode=None, generation=None, dataset=False):
    """Publish a command atomically and report acknowledgements from live writers."""
    if enable and not dataset and mode != "replay":
        raise ValueError("Hidden states require an explicit replay session")
    mode = "dataset" if dataset else "replay"
    directory = Path(root) / ".hs-control"
    if dataset:
        directory = directory / "dataset"
    directory.mkdir(mode=0o770, parents=True, exist_ok=True)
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
        command = _command(directory, dataset=dataset)
        if generation is not None and generation != command["generation"]:
            raise ValueError("Capture generation changed")
        if (
            enable
            and mode == "replay"
            and any(w.get("replay_protocol") != 2 for w in workers.values())
        ):
            raise ValueError("Upgrade all capture workers before replay")
        if enable is True and (not workers or any(w["failed"] for w in workers.values())):
            raise ValueError("Capture workers unavailable")
        # Only report a configuration shared by all live workers.
        fields = ("model", "version") if dataset else ("layers",)
        settings = {}
        for field in fields:
            values = [worker.get(field) for worker in workers.values()]
            if values and all(value == values[0] for value in values):
                settings[field] = values[0]
        if enable and not dataset:
            layers = settings.get("layers")
            if (
                not isinstance(layers, list)
                or not layers
                or any(type(i) is not int or i < 1 for i in layers)
                or layers != sorted(set(layers))
            ):
                raise ReplayConfigurationError(
                    "采集端层号缺失或不一致，请检查各 worker 的版本和层配置"
                )
        if enable is not None:
            targets = sorted(workers) if enable else command["targets"]
            if (
                command["enabled"] != enable
                or command["targets"] != targets
                or command.get("mode") != mode
            ):
                command = {"generation": uuid.uuid4().hex, "targets": targets, "enabled": enable}
                command["mode"] = mode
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
            **settings,
            state=state,
            mode=mode,
            workers=len(workers),
            confirmed=confirmed,
            generation=command["generation"],
            missing=len(missing),
        )


class WorkerControl:
    """Only the background thread touches shared storage. A stalled read expires locally."""

    def __init__(self, root, writer, *, dataset=False):
        self.dataset = dataset
        self.directory = root / ".hs-control"
        if dataset:
            self.directory = self.directory / "dataset"
        self.identity = uuid.uuid4().hex
        self.writer = writer
        self.until = 0.0
        self.replay_prefix = ""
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
                    command = _command(self.directory, dataset=self.dataset)
                    with self.writer.lock:
                        enabled = (
                            command["enabled"]
                            and self.identity in command["targets"]
                            and not self.writer.disabled
                            and not self.writer.closed
                        )
                        self.replay_prefix = (
                            "hsr_" + command["generation"] + "_"
                            if enabled and command.get("mode") == "replay"
                            else ""
                        )
                        self.until = start + LEASE if enabled else 0.0
                        drained = self.writer.inflight == 0
                    # Stop is acknowledged after all admitted batches have finished writing.
                    generation = command["generation"] if enabled or drained else None
                    report = dict(
                        generation=generation,
                        enabled=enabled,
                        failed=self.writer.disabled,
                        replay_protocol=2,
                    )
                    if self.dataset:
                        report.update(model=self.writer.model, version=self.writer.version)
                    else:
                        report["layers"] = self.writer.layers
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
