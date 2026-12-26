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
REPLAY_LEASE = 30.0


class ReplayConfigurationError(ValueError):
    """No unambiguous capture configuration is available for this round."""


class CaptureGenerationChanged(ValueError):
    """The requested capture session is no longer current."""


class DatasetOptionsError(ValueError):
    """A caller supplied invalid recording limits."""


class DatasetConflict(ValueError):
    """Recording limits cannot be applied safely to this worker group."""


def _dataset_options(options):
    options = {} if options is None else options
    if not isinstance(options, dict) or options.keys() - {
        "sample_rate",
        "max_samples",
        "duration_seconds",
    }:
        raise DatasetOptionsError("仅支持 sample_rate、max_samples 和 duration_seconds")
    rate = options.get("sample_rate", 1.0)
    if type(rate) not in (int, float) or not 0 < rate <= 1:
        raise DatasetOptionsError("sample_rate 必须大于 0 且不超过 1")
    for name in ("max_samples", "duration_seconds"):
        if name in options and (type(options[name]) is not int or not 1 <= options[name] < 2**53):
            raise DatasetOptionsError(f"{name} 必须是正的安全整数")
    return {"sample_rate": rate, **options}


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
    if "expires_at" in command and time.time() >= command["expires_at"]:
        command.update(enabled=False, stop_reason="duration_seconds")
    # Workers may encounter a command left by an older frontend during upgrades.
    if not dataset and (
        command.get("mode") != "replay" or not re.fullmatch("[a-f0-9]{32}", command["generation"])
    ):
        command["enabled"] = False
    return command


def _dataset_command(command, workers, enable, options):
    if not enable:
        return dict(command, enabled=False, stop_reason="manual", stopped_at=time.time())
    if (options["sample_rate"] < 1 or len(options) > 1) and any(
        w.get("dataset_protocol") != 1 for w in workers.values()
    ):
        raise DatasetConflict("请先升级所有问答记录端再设置采样或限额")
    targets = sorted(workers)
    if command["enabled"] and not set(command["targets"]).isdisjoint(workers):
        if command["targets"] != targets or command.get("options", {"sample_rate": 1.0}) != options:
            raise DatasetConflict("本轮正在记录，请先停止再修改参数或记录端")
        return command
    result = dict(
        generation=uuid.uuid4().hex, mode="dataset", enabled=True, targets=targets, options=options
    )
    if "duration_seconds" in options:
        result["expires_at"] = time.time() + options["duration_seconds"]
    if "max_samples" in options:
        result["reserved"] = 0
    return result


def reserve_dataset_slot(directory, generation, timestamp):
    """Reserve before publishing. A crashed writer can lose a slot but cannot exceed the cap."""
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        command = _command(directory, dataset=True)
        if command["generation"] != generation:
            return False
        # Drain records already queued before stop or expiry, within the same budget.
        if timestamp >= min(
            command.get("stopped_at", float("inf")), command.get("expires_at", float("inf"))
        ):
            return False
        limit = command["options"]["max_samples"]
        if command["reserved"] >= limit:
            return False
        command["reserved"] += 1
        if command["reserved"] == limit and command["enabled"]:
            command.update(enabled=False, stop_reason="max_samples")
        _write(directory / "command.json", command)
        return True


def capture_status(
    root, enable=None, *, mode=None, generation=None, dataset=False, options=None, managed=False
):
    """Publish a command atomically and report acknowledgements from live writers."""
    if enable and not dataset and mode != "replay":
        raise ValueError("Hidden states require an explicit replay session")
    if dataset and enable:
        options = _dataset_options(options)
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
            raise CaptureGenerationChanged("Capture generation changed")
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
        if dataset and enable is not None:
            if enable or command["enabled"]:
                updated = _dataset_command(command, workers, enable, options)
                if updated != command:
                    _write(directory / "command.json", updated)
                command = updated
        elif enable is not None:
            targets = sorted(workers) if enable else command["targets"]
            changed = (
                command["enabled"] != enable
                or command["targets"] != targets
                or command.get("mode") != mode
            )
            if enable and managed:
                if any(w.get("replay_lease") is not True for w in workers.values()):
                    raise ReplayConfigurationError("请升级所有采集 worker 以支持回放超时关闭")
                if generation is not None:
                    # A delayed renewal must never re-arm a stopped or expired session.
                    if changed or "expires_at" not in command:
                        raise CaptureGenerationChanged("Replay lease expired or workers changed")
                elif (
                    command["enabled"]
                    and "expires_at" in command
                    and not set(command["targets"]).isdisjoint(workers)
                ):
                    raise ReplayConfigurationError("已有 Web 正在管理本轮回放")
            if changed:
                command = dict(
                    generation=uuid.uuid4().hex, targets=targets, enabled=enable, mode=mode
                )
            if enable and managed:
                command["expires_at"] = time.time() + REPLAY_LEASE
            if changed or (enable and managed):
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
        if dataset:
            settings.update(command.get("options", {"sample_rate": 1.0}))
            for field in ("expires_at", "reserved", "stop_reason"):
                if field in command:
                    settings[field] = command[field]
        elif command["enabled"] and "expires_at" in command:
            settings["expires_at"] = command["expires_at"]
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
        self.session = None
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
                        until = start + LEASE if enabled else 0.0
                        if self.dataset:
                            self.session = command if enabled else None
                        if enabled and "expires_at" in command:
                            until = min(
                                until, time.monotonic() + command["expires_at"] - time.time()
                            )
                        self.until = until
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
                        report.update(
                            model=self.writer.model,
                            version=self.writer.version,
                            dataset_protocol=getattr(self.writer, "dataset_protocol", 0),
                        )
                    else:
                        report.update(layers=self.writer.layers, replay_lease=True)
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
