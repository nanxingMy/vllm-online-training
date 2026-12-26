import json
import os
import tempfile
import unittest
from pathlib import Path

from hs_capture.control import capture_status


class CaptureRestartTests(unittest.TestCase):
    def test_full_restart_does_not_inherit_enabled_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture_status(root)
            directory = root / ".hs-control"
            old = directory / "old.worker"
            old.write_text(
                json.dumps(
                    dict(replay_protocol=2, layers=[1], generation="", enabled=False, failed=False)
                )
            )
            generation = capture_status(root, True, mode="replay")["generation"]
            self.assertEqual((directory / "command.json").stat().st_mode & 0o777, 0o644)
            old.write_text(
                json.dumps(
                    dict(
                        replay_protocol=2,
                        layers=[1],
                        generation=generation,
                        enabled=True,
                        failed=False,
                    )
                )
            )
            self.assertEqual(capture_status(root)["state"], "enabled")
            os.utime(old, (1, 1))
            new = directory / "new.worker"
            new.write_text(
                json.dumps(
                    dict(
                        replay_protocol=2,
                        layers=[1],
                        generation=generation,
                        enabled=False,
                        failed=False,
                    )
                )
            )
            result = capture_status(root)
            self.assertEqual(
                (result["state"], result["confirmed"], result["missing"]), ("disabled", 1, 0)
            )
            self.assertNotEqual(capture_status(root, True, mode="replay")["generation"], generation)
