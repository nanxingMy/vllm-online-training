"""Low-load replay dispatch for a single shared XDS instance."""

import fcntl
import json
import logging
import os
import re
import threading
import time
import uuid
from http.client import HTTPException

from flask import jsonify, request

from hs_capture.control import (
    DatasetConflict,
    DatasetOptionsError,
    ReplayConfigurationError,
    _command,
    _write,
    capture_status,
)
from hs_capture.replay import LEASE_SECONDS
from tools.assemble import IncompleteLayerCoverage, assemble

from .client import call
from .monitor import MAX_AGE, number
from .replay_samples import ReplaySample, verified_index
from .xds_capture import CaptureError, XdsCapture

log = logging.getLogger(__name__)


def idle(monitor):
    service = monitor.service
    sample = monitor.sample()
    if (
        sample.level not in {"idle", "low", "medium"}
        or not monitor.fresh(sample)
        or not {"memory_pct", "kv_pct", "waiting", "running"} <= sample.values.keys()
        or sample.values["waiting"] != 0
        or sample.values["running"] != 0
    ):
        return False
    if not service.get("replay_instant_metrics"):
        return True
    try:
        data = call(service, path=service["replay_instant_metrics"])
        now = time.time()
        engines = data["decode_engines"]
        return (
            len(engines) == number(data["working_dte_num"]) > 0
            and all(e["stale"] is False for e in engines)
            and all(
                0 <= now - number(data[k]) <= MAX_AGE
                for k in ("last_valid_ts", "prefill_last_valid_ts", "decode_last_valid_ts")
            )
            and number(data["prefill_load_capacity"]) > 0
            and number(data["current_parallelism"]) == number(data["prefill_load_token"]) == 0
        )
    except (OSError, HTTPException, KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return False


def verify(root, sample, rid):
    directory = root / "verified"
    directory.mkdir(exist_ok=True)
    target = directory / sample.filename
    tmp = root / "replay" / (rid + ".tmp")
    try:
        assemble(root / "spool", [], len(sample.tokens), tmp, response_id=rid)
        if not sample.matches(tmp):
            raise ValueError("Replay token IDs or layers changed")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


class ReplayCancelled(Exception):
    """This sample remains eligible for the next round."""


class Replay:
    def __init__(self, root):
        self.root = root
        self.directory = root / "replay"
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.running = False
        self.controller = None
        self.message = "未启动"
        self.saved = 0
        self.skipped = self.deduplicated = 0
        self.incomplete = self.cancelled = 0

    def start(self, monitor):
        with self.lock:
            if self.running:
                raise ValueError("回放任务仍在执行")
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            lease = (self.directory / "lock").open("a")
            generation = None
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                dataset = capture_status(self.root, dataset=True)
                model = monitor.service.get("replay_model", monitor.service["model"])
                version = dataset.get("version")
                if dataset["workers"] and (dataset.get("model") != model or not version):
                    raise ReplayConfigurationError("请核对记录端的模型、版本和 replay_model")
                self.controller = XdsCapture(monitor.service)
                generation = self.controller.start()
                self.stop.clear()
                self.saved = self.skipped = self.deduplicated = 0
                self.incomplete = self.cancelled = 0
                self.running = True
                self.message = "等待采集端确认"
                threading.Thread(
                    target=self.run,
                    args=(monitor, generation, lease, version),
                    daemon=True,
                ).start()
            except Exception:
                if generation:
                    self.shutdown(generation)
                self.running = False
                lease.close()
                raise

    def shutdown(self, generation):
        try:
            status = self.controller.stop(generation)
            deadline = time.monotonic() + 5
            while status["state"] == "stopping" and time.monotonic() < deadline:
                time.sleep(0.2)
                status = self.controller.status()
            if status["state"] != "disabled":
                raise CaptureError("未确认 XDS 已关闭")
        except (CaptureError, KeyError):
            log.exception("Cannot confirm XDS capture shutdown")
            self.message = "请核对 XDS 采集开关状态"

    def run(self, monitor, generation, lease, version):
        try:
            with self.controller.maintain(generation, self.stop):
                deadline = time.monotonic() + 30
                while not self.stop.is_set():
                    layers = self.controller.ready(generation)
                    if layers:
                        # The HTTP frontend and this scheduler must share the same instance.
                        command = _command(self.root / ".hs-control")
                        if not command["enabled"] or command["generation"] != generation:
                            raise CaptureError("请核对 HS_ROOT 与 XDS 实例的共享目录")
                        self.process(monitor, generation, layers, version)
                        break
                    if time.monotonic() >= deadline:
                        raise CaptureError("等待 XDS 采集端确认超时")
                    self.stop.wait(0.2)
            self.message = "已停止" if self.stop.is_set() else "本轮已完成"
        except CaptureError as exc:
            self.message = str(exc)
        except Exception:
            log.exception("Replay paused")
            self.message = "回放失败，请检查服务日志后重试"
        finally:
            try:
                (self.directory / "pending.json").unlink(missing_ok=True)
            except OSError:
                self.message = "请核对回放任务目录"
            try:
                self.shutdown(generation)
            finally:
                lease.close()
                self.running = False

    def process(self, monitor, generation, layers, version):
        verified = verified_index(self.root, layers, self.stop)
        seen = set()
        model = monitor.service.get("replay_model", monitor.service["model"])
        for path in sorted((self.root / "dataset").glob("*.json")):
            key = path.stem
            if self.stop.is_set():
                break
            if not re.fullmatch("[a-f0-9]{32}", key) or path.is_symlink():
                continue
            record = json.loads(path.read_text())
            if record["model"] != model or (version and record["version"] != version):
                self.skipped += 1
                continue
            limit = monitor.service.get("replay_max_tokens")
            if (
                limit is not None
                and len(record["prompt_token_ids"]) + len(record["output_token_ids"]) > limit
            ):
                self.skipped += 1
                continue
            sample = ReplaySample.from_record(key, record, layers)
            # Cancelled and incomplete samples are eligible again in the next round.
            duplicate = sample.digest in seen
            seen.add(sample.digest)
            if duplicate or any(sample.matches(p) for p in verified.get(sample.digest, ())):
                self.deduplicated += 1
                continue
            if not self.admit(monitor, generation, layers):
                break
            try:
                if not self.dispatch(sample, generation, monitor):
                    break
            except ReplayCancelled:
                self.cancelled += 1
                continue
            except IncompleteLayerCoverage:
                self.incomplete += 1
                log.warning("Incomplete replay layer coverage for dataset key %s", key)
                continue
            self.saved += 1

    def admit(self, monitor, generation, layers):
        idle_since = None
        while not self.stop.is_set():
            if self.controller.ready(generation) != layers:
                raise CaptureError("采集状态或层号已变更，回放终止")
            if idle(monitor):
                idle_since = idle_since or time.monotonic()
                self.message = "确认连续空闲"
                if time.monotonic() - idle_since >= 5:
                    return True
            else:
                self.message = "等待空闲或监测恢复"
                idle_since = None
            self.stop.wait(1)
        return False

    def dispatch(self, sample, generation, monitor):
        attempt = uuid.uuid4().hex
        job = dict(
            protocol=2,
            key=sample.key,
            generation=generation,
            attempt=attempt,
            expires=time.time() + 5,
        )
        pending = self.directory / "pending.json"
        done = self.directory / (attempt + ".done")
        lease = self.directory / (attempt + ".lease")

        def renew():
            _write(
                lease,
                dict(generation=generation, until=time.time() + LEASE_SECONDS),
                permissions=0o600,
            )

        try:
            with self.lock:
                if self.stop.is_set():
                    return False
                self.message = "正在回放"
                renew()
                _write(pending, job, permissions=0o600)
            deadline = time.monotonic() + 180
            next_check = time.monotonic() + 1
            cancelled = False
            while not done.exists():
                now = time.monotonic()
                if now > deadline or (pending.exists() and time.time() >= job["expires"]):
                    raise TimeoutError("Replay not acknowledged")
                if not cancelled and (self.stop.is_set() or now >= next_check):
                    safe = not self.stop.is_set() and idle(monitor)
                    if not safe or self.stop.is_set():
                        cancelled = True
                        self.message = "正在取消回放"
                        lease.unlink(missing_ok=True)
                        try:
                            pending.unlink()
                        except FileNotFoundError:
                            pass  # Claimed. Wait for the consumer before another dispatch.
                        else:
                            raise ReplayCancelled
                    else:
                        renew()
                        next_check = time.monotonic() + 1
                time.sleep(0.1)
            result = json.loads(done.read_text())
            done.unlink()
            if cancelled or result.get("cancelled") or self.stop.is_set():
                raise ReplayCancelled
            if not result["ok"]:
                raise ValueError("Engine rejected replay")
        finally:
            lease.unlink(missing_ok=True)
        self.message = "正在校验"
        for attempt_number in range(10):
            try:
                verify(self.root, sample, f"hsr_{generation}_{attempt}")
                return True
            except IncompleteLayerCoverage:
                raise
            except ValueError:
                if attempt_number == 9:
                    raise
                time.sleep(1)


def register_replay(app, root, monitors):
    replay = Replay(root)
    node = os.getenv("HS_REPLAY_SERVICE")

    def controller():
        if replay.running:
            return replay.controller
        if node not in monitors:
            raise CaptureError("请配置 HS_REPLAY_SERVICE", 400)
        return XdsCapture(monitors[node].service)

    @app.get("/api/capture")
    @app.post("/api/capture/stop")
    def capture_control():
        try:
            if request.method == "GET":
                return jsonify(controller().status())
            status = controller().stop()
            return jsonify(status), 200 if status.get("state") == "disabled" else 202
        except CaptureError as exc:
            return jsonify(error=str(exc)), exc.code

    @app.get("/api/replay")
    def replay_status():
        try:
            dataset = capture_status(root, dataset=True)
            try:
                capture = controller().status()
            except CaptureError:
                capture = {"state": "unavailable", "mode": "replay"}
            count = sum(1 for _ in (root / "dataset").glob("*.json"))
            return jsonify(
                node=node,
                dataset=dataset["state"],
                recording=dataset,
                count=count,
                running=replay.running,
                message=replay.message,
                saved=replay.saved,
                skipped=replay.skipped,
                deduplicated=replay.deduplicated,
                layers=capture.get("layers"),
                incomplete=replay.incomplete,
                cancelled=replay.cancelled,
                capture=capture["state"],
                mode=capture["mode"],
            )
        except (OSError, ValueError, KeyError, TypeError):
            return jsonify(error="共享目录不可用"), 503

    @app.get("/api/dataset/status", defaults={"enable": None})
    @app.post("/api/dataset/start", defaults={"enable": True})
    @app.post("/api/dataset/stop", defaults={"enable": False})
    def dataset_control(enable):
        try:
            options = request.get_json() if enable else None
            return jsonify(capture_status(root, enable, dataset=True, options=options))
        except DatasetOptionsError as exc:
            return jsonify(error=str(exc)), 400
        except DatasetConflict as exc:
            return jsonify(error=str(exc)), 409
        except (OSError, ValueError, KeyError, TypeError):
            return jsonify(error="请检查数据记录端及共享目录权限"), 503

    @app.post("/api/replay/start")
    def start_replay():
        if not isinstance(node, str) or node not in monitors:
            return jsonify(error="请设置与共享目录对应的 HS_REPLAY_SERVICE"), 400
        monitor = monitors[node]
        limit = monitor.service.get("replay_max_tokens")
        if limit is not None and (type(limit) is not int or limit < 1):
            return jsonify(error="回放长度上限需为正整数"), 400
        if not monitor.service.get("metrics"):
            return jsonify(error="请配置 metrics，包含业务并发、排队、显存和 KV Cache 使用率"), 400
        try:
            replay.start(monitor)
            return jsonify(running=True), 202
        except CaptureError as exc:
            return jsonify(error=str(exc)), exc.code
        except ReplayConfigurationError as exc:
            return jsonify(error=str(exc)), 409
        except (OSError, ValueError, KeyError, TypeError):
            return jsonify(error="请检查当前采集模式、实例和共享目录"), 409

    @app.post("/api/replay/stop")
    def stop_replay():
        with replay.lock:
            replay.stop.set()
        return jsonify(running=replay.running), 202
