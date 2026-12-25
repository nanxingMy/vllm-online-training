"""Management endpoints for the capture workers of this XDS deployment."""

import os
import secrets
from threading import BoundedSemaphore
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .control import capture_status

_bearer = HTTPBearer(auto_error=False)
_slots = BoundedSemaphore(2)


def authorize(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]):
    expected = os.getenv("XDS_HS_CONTROL_TOKEN")
    if not expected:
        raise HTTPException(503, "Capture management is not configured")
    if credentials is None or not secrets.compare_digest(
        credentials.credentials.encode(), expected.encode()
    ):
        raise HTTPException(
            401, "Invalid capture credentials", headers={"WWW-Authenticate": "Bearer"}
        )


router = APIRouter(
    prefix="/hidden-states", tags=["hidden-states"], dependencies=[Depends(authorize)]
)


def _control(response, enable=None):
    root = os.getenv("VLLM_HS_DIR")
    if not root or not _slots.acquire(blocking=False):
        raise HTTPException(503, "Capture control unavailable")
    try:
        status = capture_status(root, enable)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise HTTPException(503, "Capture control unavailable") from exc
    finally:
        _slots.release()
    if status["state"] == "unavailable":
        response.status_code = 503
    elif enable is not None and status["state"] not in {"enabled", "disabled"}:
        response.status_code = 202
    response.headers["Cache-Control"] = "no-store"
    return status


@router.get("/status")
def status(response: Response):
    return _control(response)


@router.post("/start")
def start(response: Response):
    return _control(response, True)


@router.post("/stop")
def stop(response: Response):
    return _control(response, False)
