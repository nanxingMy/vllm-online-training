"""HTTP requests originate on the Web host. Targets come only from server configuration."""

import json
import os
import re
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit


def load_services():
    source = os.getenv("HS_SERVICES")
    services = json.loads(Path(source).read_text()) if source else {}
    for name, service in services.items():
        url = urlsplit(service["url"])
        if (
            not name
            or url.scheme not in ("http", "https")
            or not url.hostname
            or url.username
            or not service["model"]
        ):
            raise ValueError("Invalid model service configuration")
    return services


def call(service, body=None):
    url = urlsplit(service["url"])
    connection = HTTPSConnection if url.scheme == "https" else HTTPConnection
    conn = connection(url.hostname, url.port, timeout=4 if body is None else 180)
    headers = {"Content-Type": "application/json", **service.get("headers", {})}
    if key := service.get("token_env"):
        headers["Authorization"] = "Bearer " + os.environ[key]
    try:
        if body is None:
            conn.request("GET", service.get("health", "/v1/models"), headers=headers)
        else:
            conn.request("POST", url.path, json.dumps(body).encode(), headers)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        return json.loads(response.read(16 * 1024 * 1024))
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
    except (OSError, HTTPException, ValueError, KeyError):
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
