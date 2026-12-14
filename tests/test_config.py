import unittest
from pathlib import Path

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

    def test_limits(self):
        for kwargs in [dict(batches=0), dict(max_bytes=-1), dict(overflow="unknown")]:
            with self.assertRaises(ValueError):
                CaptureConfig(Path("/data"), (1,), **kwargs)

    def test_patch(self):
        group = dict(
            groupName="worker",
            maxReplicas=0,
            template=dict(spec=dict(containers=[dict(name="engine", image="old")])),
        )
        obj = dict(metadata=dict(resourceVersion="1"), spec=dict(workerGroupSpecs=[group]))
        args = (obj, ["worker"], "engine", "new", Path("/data"), "last")
        ops, undo = patches(*args)
        self.assertEqual(ops[-1]["value"], "new")
        self.assertEqual(undo[-1]["value"], "old")
        group["maxReplicas"] = 1
        with self.assertRaises(ValueError):
            patches(*args)
