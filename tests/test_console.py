import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from console.backend import create_app
from console.backend.decoders import Profile


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.files = self.root / "verified"
        self.files.mkdir()
        self.client = create_app(root=self.root, state=self.root, profiles={}).test_client()

    def sample(self, key, source="first/model", layers=(1,), value=1):
        shape = (3, len(layers), 7)
        save_file(
            dict(
                hidden_states=np.full(shape, value, dtype=np.float32),
                token_ids=np.arange(3),
                positions=np.arange(3),
                layer_ids=np.array(layers),
                computed_mask=np.ones(shape[:2], dtype=bool),
            ),
            self.files / f"{key}.safetensors",
            metadata=dict(
                model=source, architecture="Example", schema="xds-hs-assembled-1", request_ids="[]"
            ),
        )

    def index(self):
        return self.client.get("/api/samples").get_json()

    def approve(self):
        ids = {}
        for item in self.index()["items"]:
            key = item["id"]
            ids[key] = item["sha256"]
            r = self.client.post(
                f"/api/samples/{key}/review", json=dict(status="approved", sha256=ids[key])
            )
            self.assertEqual(r.status_code, 200)
        return ids

    def create(self, ids):
        return self.client.post("/api/datasets", json=dict(name="demo", samples=ids))

    def test_generic_layers(self):
        self.sample("ok", layers=(1, 3, 4, 5, 12), value=1e-8)
        self.sample("zero", value=0)
        self.sample("nan", value=float("nan"))
        self.sample("repeat", layers=(2, 2))
        index = self.index()
        self.assertEqual(len(index["errors"]), 3)
        self.assertEqual(index["items"][0]["shape"], [3, 5, 7])
        self.assertEqual(index["items"][0]["prompt"], "")
        detail = self.client.get("/api/samples/ok").json
        self.assertGreater(detail["rms"][0][-1], 0)

    def test_portable_sample_references(self):
        self.sample("local", str(self.root / "model" / "v1"))
        index = self.index()
        self.assertEqual(index["root"], ".")
        self.assertEqual(index["items"][0]["model"], "model")
        doc = self.create(self.approve()).json
        self.assertEqual(doc["path_base"], "HS_ROOT")
        self.assertEqual(doc["samples"][0]["path"], "verified/local.safetensors")
        self.assertNotIn(str(self.root), str(index))
        self.assertNotIn(str(self.root), str(doc))

    def test_incompatible_sources(self):
        self.sample("a")
        self.sample("b", "second/model")
        self.assertEqual(self.create(self.approve()).status_code, 422)

    def test_manifest_and_replacement(self):
        self.sample("a")
        ids = self.approve()
        response = self.create(ids)
        self.assertEqual(response.status_code, 201)
        doc = response.json
        self.assertEqual(self.client.get(f"/api/datasets/{doc['id']}/manifest").json, doc)
        self.sample("a", value=2)
        self.assertEqual(self.create(ids).status_code, 409)
        self.assertEqual(self.index()["items"][0]["status"], "pending")

    def test_invalid_json(self):
        for body in [[], {"name": 123}]:
            self.assertEqual(self.client.post("/api/datasets", json=body).status_code, 400)

    def test_templates(self):
        for user, assistant in [("[Q]", "[A]"), ("<u>", "<a>")]:
            profile = Profile("unused", user, assistant, "<end>")
            turn = f"{user}question{assistant}<think>internal"
            self.assertEqual(profile.extract(turn), ("question", ""))
            self.assertEqual(
                profile.extract(turn + "</think>answer<end>tail"), ("question", "answer")
            )
