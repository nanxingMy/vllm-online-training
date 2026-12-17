import configparser
import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from xds import prepare_package
from xds.vllm_xds_engine import hidden_states_patch as plugin


class PluginPackageTests(unittest.TestCase):
    def test_overlay_preserves_entry_points_and_upstream(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pkg in ("xds", "vllm_xds_engine"):
                (root / pkg).mkdir()
                (root / pkg / "__init__.py").touch()
            metadata = Path("vllm_xds_engine-1.dist-info/entry_points.txt")
            (root / metadata).parent.mkdir()
            before = (
                "[xds.backend]\nvllm = engine.backend\n[vllm.general_plugins]\nOther = mods:f\n"
            )
            (root / metadata).write_text(before)
            out = root / "overlay"
            prepare_package.prepare(root, out)
            self.assertEqual((root / metadata).read_text(), before)
            self.assertEqual(len([p for p in out.rglob("*") if p.is_file()]), 6)
            self.assertFalse((out / "vllm").exists())
            config = configparser.ConfigParser()
            config.optionxform = str
            config.read(out / metadata)
            self.assertEqual(config["xds.backend"]["vllm"], "engine.backend")
            self.assertEqual(config["vllm.general_plugins"]["Other"], "mods:f")
            fragment = prepare_package.HERE / "vllm_xds_engine/entry_points.fragment.toml"
            wheel_entries = tomllib.loads(fragment.read_text())["project"]["entry-points"]
            self.assertEqual(
                config["vllm.general_plugins"]["xds_hidden_states"],
                wheel_entries["vllm.general_plugins"]["xds_hidden_states"],
            )
            generated = (out / metadata).read_bytes()
            self.assertEqual(prepare_package.overlay(metadata, generated)[metadata], generated)

    def test_disabled_or_incompatible_plugin(self):
        with patch.object(
            plugin, "_install", side_effect=ValueError("revision mismatch")
        ) as install:
            with patch.dict(os.environ, {"VLLM_HS_DIR": ""}):
                plugin.register()
                install.assert_not_called()
            with patch.dict(os.environ, {"VLLM_HS_DIR": "."}), self.assertLogs(plugin.log, "ERROR"):
                plugin.register()
                install.assert_called_once_with()
