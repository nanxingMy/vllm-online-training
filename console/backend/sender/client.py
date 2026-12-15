"""HTTP requests originate on the Web host. Targets come only from server configuration."""

import json
import os
import re
import uuid
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit


def load_services():
    source = os.getenv("HS_SERVICES")
    services = json.loads(Path(source).read_text()) if source else {}
    if not isinstance(services, dict):
        raise ValueError("Expected a mapping of services")
    targets = set()
    for name, service in services.items():
        if not isinstance(service, dict) or not isinstance(service.get("url"), str):
            raise ValueError("Missing service URL")
        maximum = service.get("max_tokens", 512)
        if type(maximum) is not int or maximum < 1 or not isinstance(service.get("model"), str):
            raise ValueError("Invalid model or token cap")
        metrics = service.get("metrics")
        if isinstance(metrics, dict) and urlsplit(metrics.get("url", "")).scheme not in (
            "http",
            "https",
        ):
            raise ValueError("Invalid monitoring URL")
        url = urlsplit(service["url"])
        target = (url.hostname, url.port, url.path, service["model"])
        if target in targets:
            raise ValueError("Duplicate service target")
        targets.add(target)
        if service.get("metrics_format", "json") not in ("prometheus_text", "json"):
            raise ValueError("Unknown metrics format")
        if not isinstance(service.get("headers", {}), dict):
            raise ValueError("Expected a mapping of HTTP headers")
        if (
            metrics is not None
            and not isinstance(metrics, dict)
            and not (
                isinstance(metrics, str)
                and metrics.startswith("/")
                and not metrics.startswith("//")
            )
        ):
            raise ValueError("Expected a local metrics path or a URL configuration")
        if (
            not name
            or url.scheme not in ("http", "https")
            or not url.hostname
            or url.username
            or not service["model"]
        ):
            raise ValueError("Invalid model service configuration")
    return services


def call(service, body=None, *, path=None, monitor=False, text=False):
    url = urlsplit(service["url"])
    target = url.path or "/"
    if url.query:
        target += "?" + url.query
    connection = HTTPSConnection if url.scheme == "https" else HTTPConnection
    conn = connection(url.hostname, url.port, timeout=2 if body is None else 180)
    headers = {"Content-Type": "application/json", **service.get("headers", {})}
    if key := service.get("token_env"):
        headers["Authorization"] = "Bearer " + os.environ[key]
    try:
        if body is None:
            conn.request(
                "GET",
                target if monitor else path or service.get("health", "/v1/models"),
                headers=headers,
            )
        else:
            headers["X-Hidden-States-Capture"] = "true"
            headers["X-Request-Id"] = "hs_" + uuid.uuid4().hex
            if service.get("request_id_body") is True:
                body["request_id"] = headers["X-Request-Id"]
            conn.request("POST", target, json.dumps(body).encode(), headers)
        response = conn.getresponse()
        if response.status != 200:
            response.close()
            raise ValueError(f"HTTP {response.status}")
        with response:
            payload = response.read(16 * 1024 * 1024 + 1)
            if len(payload) > 16 * 1024 * 1024:
                raise ValueError("Response too large")
            return payload.decode() if text else json.loads(payload)
    finally:
        conn.close()


def available(service):
    try:
        data = call(service)
        models = data.get("data", []) if isinstance(data, dict) else data
        return isinstance(models, list) and any(
            isinstance(m, dict)
            and service["model"] in (m.get("id"), m.get("model"), m.get("model_endpoint"))
            and m.get("status", "ACTIVE") == "ACTIVE"
            for m in models
        )
    except (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return False


def send(service, messages):
    result = call(
        service,
        dict(
            model=service["model"],
            messages=messages,
            stream=False,
            max_tokens=service.get("max_tokens", 512),
        ),
    )
    rid = result["id"]
    total = result["usage"]["total_tokens"]
    if (
        not result.get("choices")
        or not isinstance(rid, str)
        or not re.fullmatch("[A-Za-z0-9_-]{1,160}", rid)
        or type(total) is not int
        or total < 2
    ):
        raise ValueError("Invalid completion")
    return rid, total
