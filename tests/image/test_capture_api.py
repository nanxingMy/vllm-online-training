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
            self.assertEqual(api.post(path + "/start").status_code, 404)
            self.assertEqual(api.post(path + "/start", headers=headers).status_code, 404)
            self.assertNotIn(path + "/start", app.openapi()["paths"])
            self.assertEqual(api.post(path + "/stop").status_code, 401)
            self.assertEqual(api.get(path + "/status").status_code, 401)
            self.assertEqual(api.post("/xds/v1/dataset/start").status_code, 401)
            self.assertFalse((Path(tmp) / ".hs-control").exists())
            self.assertEqual(api.get(path + "/status", headers=headers).status_code, 503)
            self.assertEqual(api.post(path + "/stop", headers=headers).status_code, 503)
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
