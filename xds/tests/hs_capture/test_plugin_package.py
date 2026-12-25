import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from xds import prepare_package
from xds.vllm_xds.vllm_xds_engine.vllm_xds_engine import hidden_states_patch as plugin


class PluginPackageTests(unittest.TestCase):
    def test_overlay_preserves_registry_and_can_be_rebuilt(self):
        ray, spawn = prepare_package.REGISTRIES
        sources = {
            prepare_package.SERVING[0]: b"""        )
        logger.info(f"ServingChat.init completed, cost {time.perf_counter()-_serving_start:.2f} s")
""",
            prepare_package.SERVING[1]: b"""                )
            tokenizer = self._vllm_engine.engine.get_tokenizer()
""",
            prepare_package.FRONTEND: b"""    app.include_router(cluster_info_router, prefix=_FE_ROUTE_PREFIX)
    app.include_router(models_router, prefix=_FE_ROUTE_PREFIX)
    app.include_router(chat_router, prefix=_FE_ROUTE_PREFIX)
""",
            ray: """GLOBAL_VLLM_PATCH = [
    "XDSDelegatingParser",
    "XDSEngineCoreCollectiveRpc",
]


def register_vllm_patches():
    # 根据环境配置应用补丁
    manager.apply_from_env("vllm")
""".encode(),
            spawn: b"""import os

def _apply_patch_safely(patch_class, name=None):
    patch_class.apply()


def register_subprocess_patches():
    register_model_patches()
""",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, data in sources.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(data)
            output = root / "overlay"
            prepare_package.prepare(root, output)
            files = {p.relative_to(output): p.read_bytes() for p in output.rglob("*.py")}
            self.assertIn(b"attach(self)", files[prepare_package.SERVING[0]])
            self.assertIn(b"recorder.observe", files[prepare_package.SERVING[1]])
            self.assertIn(Path("xds/hs_capture/dataset.py"), files)
            self.assertIn(Path("xds/hs_capture/replay.py"), files)
            self.assertEqual(prepare_package.overlay(files), files)
            self.assertIn(b'manager.register("XDSHiddenStates"', files[ray])
            self.assertIn(b"_apply_patch_safely(XDSHiddenStates)", files[spawn])
            self.assertEqual((root / ray).read_bytes(), sources[ray])
            (root / spawn).write_text("incompatible")
            with self.assertRaises(subprocess.CalledProcessError):
                prepare_package.prepare(root, root / "incompatible")
            self.assertFalse((root / "incompatible").exists())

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
