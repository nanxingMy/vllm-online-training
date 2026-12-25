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


router = APIRouter(tags=["hidden-states"], dependencies=[Depends(authorize)])


def _control(response, enable=None, *, dataset=False):
    root = os.getenv("VLLM_HS_DIR")
    if not root or not _slots.acquire(blocking=False):
        raise HTTPException(503, "Capture control unavailable")
    try:
        status = capture_status(root, enable, dataset=dataset)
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


@router.get("/hidden-states/status")
def status(response: Response):
    return _control(response)


@router.post("/hidden-states/start")
def start(response: Response):
    return _control(response, True)


@router.post("/hidden-states/stop")
def stop(response: Response):
    return _control(response, False)


@router.get("/dataset/status")
def dataset_status(response: Response):
    return _control(response, dataset=True)


@router.post("/dataset/start")
def dataset_start(response: Response):
    return _control(response, True, dataset=True)


@router.post("/dataset/stop")
def dataset_stop(response: Response):
    return _control(response, False, dataset=True)
