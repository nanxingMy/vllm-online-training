import os
import unittest
from pathlib import Path
from unittest.mock import patch

from deploy.build import declare_capture_env
from deploy.ray import patches
from hs_capture.config import CaptureConfig, resolve_layers


class ConfigurationTests(unittest.TestCase):
    def test_layers(self):
        self.assertEqual(resolve_layers("36,37,38,last", 40), (36, 37, 38, 40))
        self.assertEqual(resolve_layers("last:2,1", 7), (1, 6, 7))
        self.assertEqual(resolve_layers(None, 6), (6,))
        for spec in ("0", "-1", "last:0", "last:8", "7,last", "1,", ""):
            with self.assertRaises(ValueError):
                resolve_layers(spec, 7)

    def test_image_defaults(self):
        cfg = {"config": {"Env": ["VLLM_USAGE_SOURCE=test"], "Entrypoint": ["vllm", "serve"]}}
        declare_capture_env(cfg)
        declare_capture_env(cfg)
        self.assertEqual(
            cfg["config"]["Env"], ["VLLM_USAGE_SOURCE=test", "VLLM_HS_DIR=", "VLLM_HS_LAYERS="]
        )
        self.assertEqual(cfg["config"]["Entrypoint"], ["vllm", "serve"])
        with patch.dict(os.environ, {"VLLM_HS_LAYERS": ""}, clear=True):
            self.assertEqual(CaptureConfig.from_env(Path.cwd() / "data", 40).layers, (8, 16, 26))
            os.environ["VLLM_HS_LAYERS"] = "36,37,38,last"
            self.assertEqual(
                CaptureConfig.from_env(Path.cwd() / "data", 40).layers, (36, 37, 38, 40)
            )

    def test_relative_directory(self):
        cfg = CaptureConfig.from_env(Path("data"), 40)
        self.assertEqual(cfg.root, Path.cwd() / "data")
        with self.assertRaises(ValueError):
            CaptureConfig.from_env(Path("${VLLM_HS_DIR}"), 40)

    def test_limits(self):
        for kwargs in [dict(batches=0), dict(max_bytes=-1), dict(overflow="unknown")]:
            with self.assertRaises(ValueError):
                CaptureConfig(Path("data"), (1,), **kwargs)

    def test_patch(self):
        group = dict(
            groupName="worker",
            maxReplicas=0,
            template=dict(spec=dict(containers=[dict(name="engine", image="old")])),
        )
        obj = dict(metadata=dict(resourceVersion="1"), spec=dict(workerGroupSpecs=[group]))
        args = (obj, ["worker"], "engine", "new", Path.cwd() / "data", "last")
        ops, undo = patches(*args)
        self.assertEqual(ops[-1]["value"], "new")
        self.assertEqual(undo[-1]["value"], "old")
        group["maxReplicas"] = 1
        with self.assertRaises(ValueError):
            patches(*args)
