"""Run the real XDS capture routes on a temporary loopback port."""

import os
import socket
import threading
import time
from contextlib import contextmanager
from unittest.mock import patch

import uvicorn
from fastapi import FastAPI

from hs_capture.control import _write
from xds.hs_capture.api import router


@contextmanager
def frontend(root):
    app = FastAPI()
    app.include_router(router, prefix="/xds/v1")
    calls = []

    @app.middleware("http")
    async def audit(request, call_next):
        calls.append((request.method, request.url.path.rsplit("/", 1)[-1]))
        return await call_next(request)

    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off", ws="none"))
    services = root / "services.json"
    with (
        socket.socket() as sock,
        patch.dict(
            os.environ,
            VLLM_HS_DIR=str(root),
            XDS_HS_CONTROL_TOKEN="test-only",
            HS_REPLAY_SERVICE="node",
            HS_SERVICES=str(services),
        ),
    ):
        sock.bind(("127.0.0.1", 0))
        service = dict(
            model="m",
            url=f"http://127.0.0.1:{sock.getsockname()[1]}/xds/v1/chat/completions",
            metrics="/load",
        )
        _write(services, {"node": service})
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 3
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Test frontend did not start")
                time.sleep(0.01)
            yield calls
        finally:
            server.should_exit = True
            thread.join(3)
