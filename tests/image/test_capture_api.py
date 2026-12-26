"""Exercise the XDS FastAPI routes using the image's frontend dependencies."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from xds.hs_capture.api import router


class CaptureRouterTests(unittest.TestCase):
    def test_authentication_and_worker_acknowledgement(self):
        app = FastAPI()
        app.include_router(router, prefix="/xds/v1")
        api = TestClient(app)
        path = "/xds/v1/hidden-states"
        headers = {"Authorization": "Bearer test-only"}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"VLLM_HS_DIR": tmp, "XDS_HS_CONTROL_TOKEN": "test-only"}),
        ):
            self.assertEqual(api.post(path + "/start").status_code, 401)
            self.assertIn(path + "/start", app.openapi()["paths"])
            self.assertEqual(api.post(path + "/stop").status_code, 401)
            self.assertEqual(api.get(path + "/status").status_code, 401)
            self.assertEqual(api.post("/xds/v1/dataset/start").status_code, 401)
            self.assertFalse((Path(tmp) / ".hs-control").exists())
            self.assertEqual(api.get(path + "/status", headers=headers).status_code, 503)
            self.assertEqual(api.post(path + "/stop", headers=headers).status_code, 503)
            self.assertEqual(api.post(path + "/start", headers=headers).status_code, 503)
            worker = Path(tmp, ".hs-control", "one.worker")
            heartbeat = dict(
                generation="", enabled=False, failed=False, replay_protocol=2, layers=[1]
            )
            worker.write_text(json.dumps(heartbeat))
            for invalid in ({"mode": "direct"}, {"enabled": True}):
                self.assertEqual(
                    api.post(path + "/start", headers=headers, json=invalid).status_code, 422
                )
            start = api.post(path + "/start", headers=headers)
            self.assertEqual(start.status_code, 202)
            self.assertTrue(start.json()["replay_only"])
            self.assertEqual(start.json()["mode"], "replay")
            generation = start.json()["generation"]
            worker.write_text(json.dumps(dict(heartbeat, enabled=True, generation=generation)))
            self.assertEqual(api.get(path + "/status", headers=headers).json()["state"], "enabled")
            self.assertEqual(
                api.post(path + "/start", headers=headers, json={}).json()["generation"], generation
            )
            stale = api.post(path + "/stop", headers=headers, json={"generation": "0" * 32})
            self.assertEqual(stale.status_code, 409)
            self.assertEqual(api.get(path + "/status", headers=headers).json()["state"], "enabled")
            self.assertEqual(
                api.post(
                    path + "/stop", headers=headers, json={"generation": generation}
                ).status_code,
                202,
            )
            path = "/xds/v1/dataset"
            self.assertEqual(api.post(path + "/start", headers=headers).status_code, 503)
            worker = Path(tmp, ".hs-control", "dataset", "one.worker")
            worker.write_text('{"failed":false,"enabled":false,"generation":""}')
            self.assertEqual(api.get(path + "/status", headers=headers).json()["state"], "disabled")
            start = api.post(path + "/start", headers=headers)
            self.assertEqual(start.status_code, 202)
            self.assertEqual(start.json()["state"], "starting")
            generation = start.json()["generation"]

            worker.write_text(json.dumps(dict(failed=False, enabled=True, generation=generation)))
            self.assertEqual(api.get(path + "/status", headers=headers).json()["state"], "enabled")
            self.assertEqual(api.post(path + "/start", headers=headers).status_code, 200)
            stop = api.post(path + "/stop", headers=headers)
            self.assertEqual(stop.status_code, 202)
            worker.write_text(
                json.dumps(dict(failed=False, enabled=False, generation=stop.json()["generation"]))
            )
            self.assertEqual(api.get(path + "/status", headers=headers).json()["state"], "disabled")

    def test_recording_parameters(self):
        app = FastAPI()
        app.include_router(router, prefix="/xds/v1")
        api = TestClient(app)
        path = "/xds/v1/dataset"
        headers = {"Authorization": "Bearer test-only"}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"VLLM_HS_DIR": tmp, "XDS_HS_CONTROL_TOKEN": "test-only"}),
        ):
            worker = Path(tmp, ".hs-control", "dataset", "one.worker")
            worker.parent.mkdir(parents=True)
            worker.write_text(
                json.dumps(dict(generation="", enabled=False, failed=False, dataset_protocol=1))
            )
            options = dict(sample_rate=0.1, max_samples=10000, duration_seconds=3600)
            self.assertEqual(api.post(path + "/start", json=options).status_code, 401)
            for invalid in (
                {"max_samples": 0},
                {"sample_rate": True},
                {"duration_seconds": "1"},
                {"limit": 5},
            ):
                response = api.post(path + "/start", headers=headers, json=invalid)
                self.assertEqual(response.status_code, 422)
            start = api.post(path + "/start", headers=headers, json=options)
            self.assertEqual(start.status_code, 202)
            status = api.get(path + "/status", headers=headers).json()
            for key, value in options.items():
                self.assertEqual(status[key], value)
            self.assertEqual(status["reserved"], 0)
            self.assertEqual(api.post(path + "/start", headers=headers, json={}).status_code, 409)
            self.assertEqual(
                api.post(path + "/stop", headers=headers).json()["stop_reason"], "manual"
            )
