"""Replay-only control on the XDS frontend bound to the Web scheduler."""

import json
import os
import re
import threading
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from urllib.parse import urlsplit

RENEW_INTERVAL = 10.0


class CaptureError(Exception):
    def __init__(self, message, code=502):
        super().__init__(message)
        self.code = code


class XdsCapture:
    def __init__(self, service):
        self.url = urlsplit(service["url"])
        self.token = os.getenv("XDS_HS_CONTROL_TOKEN")
        if not self.token:
            raise CaptureError("请为 Web 服务配置 XDS_HS_CONTROL_TOKEN", 400)

    def _request(self, action, body=None):
        # Never forward inference credentials or follow redirects with the management token.
        connection = HTTPSConnection if self.url.scheme == "https" else HTTPConnection
        conn = connection(self.url.hostname, self.url.port, timeout=2)
        headers = {
            "Authorization": "Bearer " + self.token,
            "Content-Type": "application/json",
        }
        try:
            conn.request(
                "GET" if body is None else "POST",
                f"/xds/v1/hidden-states/{action}",
                body=None if body is None else json.dumps(body),
                headers=headers,
            )
            with conn.getresponse() as response:
                if response.status not in (200, 202):
                    raise CaptureError(
                        f"XDS 采集接口 {action} 返回 HTTP {response.status}",
                        409 if response.status == 409 else 502,
                    )
                data = json.loads(response.read(65537))
        except (OSError, HTTPException, ValueError) as exc:
            raise CaptureError(f"无法读取 XDS 采集接口 {action}") from exc
        finally:
            conn.close()
        if (
            not isinstance(data, dict)
            or data.get("replay_only") is not True
            or data.get("mode") != "replay"
        ):
            raise CaptureError("XDS 未确认仅采集回放请求，请检查前端版本", 409)
        return data

    def status(self):
        return self._request("status")

    def start(self):
        # Legacy frontends exposed the same POST path for direct business capture.
        current = self.status()
        if current.get("state") not in ("disabled", "starting", "enabled"):
            raise CaptureError("XDS 采集端尚未就绪", 409)
        data = self._request("start", {"mode": "replay", "managed": True})
        generation = data.get("generation")
        if not isinstance(generation, str) or not re.fullmatch(r"[0-9a-f]{32}", generation):
            raise CaptureError("XDS 返回的回放轮次无效")
        if not data.get("expires_at"):
            raise CaptureError("XDS 未确认回放自动关闭时间")
        return generation

    @contextmanager
    def maintain(self, generation, stop):
        """Renew even while the scheduler is verifying a long sample."""
        finished = threading.Event()
        errors = []

        def renew():
            while not finished.wait(RENEW_INTERVAL) and not stop.is_set():
                try:
                    result = self._request(
                        "start", {"mode": "replay", "managed": True, "generation": generation}
                    )
                    if result.get("generation") != generation or not result.get("expires_at"):
                        raise CaptureError("XDS 回放续期失败")
                except CaptureError as exc:
                    errors.append(exc)
                    stop.set()
                    return

        thread = threading.Thread(target=renew, daemon=True)
        thread.start()
        try:
            yield
        finally:
            finished.set()
            thread.join()
        if errors:
            raise errors[0]

    def stop(self, generation=None):
        return self._request("stop", {"generation": generation} if generation else {})

    def ready(self, generation):
        data = self.status()
        if data.get("generation") != generation:
            raise CaptureError("XDS 回放轮次已变更", 409)
        if data.get("state") == "starting":
            return None
        layers = data.get("layers")
        if (
            data.get("state") != "enabled"
            or type(data.get("workers")) is not int
            or data["workers"] < 1
            or data.get("confirmed") != data["workers"]
            or data.get("missing") != 0
            or not isinstance(layers, list)
            or not layers
            or any(type(layer) is not int or layer < 1 for layer in layers)
            or layers != sorted(set(layers))
        ):
            raise CaptureError("XDS 采集端未全部确认或层号不一致", 409)
        return tuple(layers)
