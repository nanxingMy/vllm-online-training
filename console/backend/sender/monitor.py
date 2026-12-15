"""Read-only load sampling. A missing or expired observation never grants capacity."""

import math
import threading
import time
from dataclasses import dataclass, field
from http.client import HTTPException

from prometheus_client.parser import text_string_to_metric_families

from .client import available, call

LIMITS = {
    "waiting": 1,
    "running": 8,
    "kv_pct": 75,
    "gpu_pct": 85,
    "memory_pct": 95,
    "ttft_ms": 1000,
    "tpot_ms": 100,
}
REQUIRED = {"waiting", "running", "kv_pct"}
POLL_SECONDS = 1
MAX_AGE = 10


@dataclass(frozen=True)
class Sample:
    level: str
    reason: str
    values: dict = field(default_factory=dict)
    timestamp: float = 0

    def capacity(self, parallel, rate):
        if self.level == "idle":
            return parallel, rate
        if self.level == "low":
            return max(1, parallel // 2), min(rate or 2, 2)
        if self.level == "medium":
            return 1, 0.5
        return 0, 0


def number(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("Expected nonnegative finite number")
    return value


def read_vector(data, model):
    """Prometheus instant query with a field label per metric, scoped to one service."""
    if data.get("status") != "success" or data["data"]["resultType"] != "vector":
        raise ValueError("Invalid instant query")
    values = {}
    timestamps = []
    for row in data["data"]["result"]:
        labels = row["metric"]
        if labels.get("model") != model:
            continue
        key = labels["field"]
        if key not in LIMITS or key in values:
            raise ValueError("Expected one series per field")
        stamp, value = row["value"]
        timestamps.append(number(stamp))
        values[key] = float(value)
    return dict(values, model=model, timestamp=min(timestamps))


def evaluate(data, service, now):
    if not isinstance(data, dict):
        raise ValueError("Invalid metrics")
    if "data" in data:
        data = read_vector(data, service["model"])
    if data["model"] != service["model"]:
        raise ValueError("Wrong model")
    stamp = number(data["timestamp"])
    if not 0 <= now - stamp <= MAX_AGE:
        return Sample("unknown", "监测已过期或时钟不一致")
    limits = service.get("limits", {})
    if not isinstance(limits, dict) or not limits.keys() <= LIMITS.keys():
        raise ValueError("Invalid thresholds")
    values = {k: number(data[k]) for k in LIMITS if k in data}
    if not (REQUIRED | limits.keys()) <= values.keys():
        return Sample("unknown", "缺少必要指标")
    scores = {}
    for key, value in values.items():
        limit = number(limits.get(key, LIMITS[key]))
        if not limit or (key.endswith("_pct") and (value > 100 or limit > 100)):
            raise ValueError("Invalid value or threshold")
        scores[key] = value / limit
    key = max(scores, key=scores.get)
    load = scores[key]
    if load >= 1:
        return Sample("high", f"{key} 达到暂停阈值", values, stamp)
    if load >= 0.75:
        return Sample("medium", "中负载 · 最多每两秒一条", values, stamp)
    if load >= 0.5:
        return Sample("low", "低负载 · 降低并发与速率", values, stamp)
    return Sample("idle", "负载正常", values, stamp)


def read_scrape(text, service):
    """Direct live exposition only. Use the busiest replica for each gauge."""
    mapping = {
        "vllm:num_requests_running": ("running", 1),
        "vllm:num_requests_waiting": ("waiting", 1),
        "vllm:kv_cache_usage_perc": ("kv_pct", 100),
        "vllm:gpu_cache_usage_perc": ("kv_pct", 100),
        "DCGM_FI_DEV_GPU_UTIL": ("gpu_pct", 1),
    }
    for key, name in service.get("gauges", {}).items():
        if key not in LIMITS:
            raise ValueError("Unexpected metric")
        mapping[name] = (key, 1)
    result = {"timestamp": time.time(), "model": service["model"]}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name not in mapping:
                continue
            model = sample.labels.get("model_name", sample.labels.get("model"))
            if model is not None and model != service["model"]:
                continue
            if sample.timestamp is not None:
                result["timestamp"] = min(result["timestamp"], number(float(sample.timestamp)))
            key, scale = mapping[sample.name]
            result[key] = max(result.get(key, 0), number(sample.value) * scale)
    return result


def observe(service):
    if not available(service):
        return Sample("offline", "模型服务离线")
    source = service.get("metrics")
    if not source:
        return Sample("unknown", "未配置负载监测")
    try:
        text = service.get("metrics_format") == "prometheus_text"
        if isinstance(source, str) and source.startswith("/") and not source.startswith("//"):
            data = call(service, path=source, text=text)
        else:
            # A separate monitoring host must not inherit model credentials.
            data = call(source, monitor=True, text=text)
        if text:
            data = read_scrape(data, service)
        return evaluate(data, service, time.time())
    except (
        HTTPException,
        ValueError,
        TypeError,
        OSError,
        KeyError,
        IndexError,
        OverflowError,
        AttributeError,
        RuntimeError,
    ):
        return Sample("unknown", "监测异常或指标格式错误")


class Monitor:
    """One shared probe per endpoint for the dashboard and dispatch loop."""

    def __init__(self, service):
        self.service = service
        self.lock = threading.Lock()
        self.cached = None
        self.next_poll = 0
        self.blocked = False
        self.recovery_stamp = None
        self.retry_after = 0

    def backoff(self):
        with self.lock:
            self.retry_after = time.monotonic() + 5
            self.next_poll = 0

    def fresh(self, sample):
        """Recheck if admission waited on a database lock or another observer."""
        return (
            sample is self.cached
            and time.monotonic() < self.next_poll
            and 0 <= time.time() - sample.timestamp <= MAX_AGE
        )

    def sample(self):
        with self.lock:
            now = time.monotonic()
            if now < self.retry_after:
                self.blocked = True
                self.recovery_stamp = None
                return Sample("unknown", "推理请求失败，等待重新确认负载")
            if (
                self.cached
                and now < self.next_poll
                and (
                    not self.cached.timestamp or 0 <= time.time() - self.cached.timestamp <= MAX_AGE
                )
            ):
                return self.cached
            sample = observe(self.service)
            if sample.level in {"offline", "unknown", "high"}:
                self.blocked = True
                self.recovery_stamp = None
            elif self.blocked:
                if self.recovery_stamp is None:
                    self.recovery_stamp = sample.timestamp
                if sample.timestamp <= self.recovery_stamp:
                    sample = Sample(
                        "recovering", "等待第二次新鲜的正常采样", sample.values, sample.timestamp
                    )
                else:
                    self.blocked = False
            self.cached = sample
            self.next_poll = time.monotonic() + POLL_SECONDS
            return sample
