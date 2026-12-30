"""Use a small source tree matching the XDS patch contexts. No installed XDS required."""

import contextlib
import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import sync_xds


class SyncTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.package = self.root / "inference/python/xds"
        self.vllm = self.root / "inference/vllm_xds"
        self.engine = self.vllm / "vllm_xds_engine/vllm_xds_engine"
        self.registry = self.vllm / "vllm_xds_patch/vllm_xds_patch"
        self.frontend = self.package / "frontend/frontend_executor.py"
        self.module = self.package / "hs_capture/api.py"
        self.chart = self.root / sync_xds.CHART
        self.write(self.package / "__init__.py", "")
        self.write(
            self.frontend,
            """def setup():
    app.include_router(models_router, prefix=_FE_ROUTE_PREFIX)
    app.include_router(chat_router, prefix=_FE_ROUTE_PREFIX)
""",
        )
        self.write(
            self.registry / "patch/__init__.py",
            """GLOBAL_VLLM_PATCH = [
    "XDSDelegatingParser",
    "XDSEngineCoreCollectiveRpc",
]

def register_vllm_patches():
    # 根据环境配置应用补丁
    manager.apply_from_env("vllm")
""",
        )
        self.write(
            self.registry / "patch_registration.py",
            """import os

def _apply_patch_safely(patch_class, name=None):
    pass

def register_subprocess_patches():
    register_model_patches()
""",
        )
        self.write(
            self.engine / "task_executor/vllm_inference_task_executor.py",
            """class Actor:
    def init(self):
        initialize(
        )
        logger.info(f"ServingChat.init completed, cost {time.perf_counter()-_serving_start:.2f} s")
""",
        )
        self.write(
            self.engine / "entrypoints/openai/chat_completion/serving.py",
            """class Chat:
    def respond(self):
        if task:
            if ready:
                result_generator = generate(
                )
            tokenizer = self._vllm_engine.engine.get_tokenizer()
""",
        )
        self.write(self.chart / "values.yaml", "existing: true\n")

    def write(self, path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())

    def run_cli(self, *args, fail=False):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            if fail:
                with self.assertRaises(SystemExit) as exc:
                    sync_xds.main(["--target", str(self.root), *args])
                self.assertNotEqual(exc.exception.code, 0)
            else:
                sync_xds.main(["--target", str(self.root), *args])
        return output.getvalue()

    def snapshot(self):
        return {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}

    def test_preview_apply_repeat_and_crlf(self):
        self.frontend.write_bytes(self.frontend.read_bytes().replace(b"\n", b"\r\n"))
        original = self.snapshot()
        self.assertIn("14 个文件", self.run_cli("--dry-run"))
        self.assertEqual(original, self.snapshot())
        self.run_cli()
        self.assertIn("/hidden-states/start", self.module.read_text())
        self.assertIn("capture_router", self.frontend.read_text())
        self.assertIn(b"\r\n", self.frontend.read_bytes())
        self.assertTrue((self.engine / "hidden_states_patch.py").exists())
        self.assertIn("XDSHiddenStates", (self.registry / "patch_registration.py").read_text())
        updated = self.snapshot()
        self.assertIn("无需修改", self.run_cli())
        self.assertEqual(updated, self.snapshot())

    def test_partly_applied_patches_and_missing_module(self):
        before = self.snapshot()
        self.run_cli()
        expected = self.snapshot()
        self.module.unlink()
        actor = self.engine / "task_executor/vllm_inference_task_executor.py"
        actor.write_bytes(before[actor])
        ray = self.registry / "patch/__init__.py"
        ray.write_bytes(expected[ray].replace(b'    "XDSHiddenStates",\n', b""))
        spawn = self.registry / "patch_registration.py"
        spawn.write_bytes(before[spawn] + b"    _apply_patch_safely(XDSHiddenStates)\n")
        partial = self.snapshot()
        self.assertIn("4 个文件", self.run_cli("--dry-run"))
        self.assertEqual(partial, self.snapshot())
        self.assertIn("4 个文件", self.run_cli())
        self.assertEqual(expected, self.snapshot())
        self.assertIn("无需修改", self.run_cli())

    def test_custom_edit_inside_registration_block_is_not_overwritten(self):
        self.run_cli()
        self.module.unlink()
        self.frontend.write_bytes(
            self.frontend.read_bytes().replace(b"capture_router", b"custom_router")
        )
        partial = self.snapshot()
        self.run_cli(fail=True)
        self.assertEqual(partial, self.snapshot())

    def test_conflicts_and_missing_sources_leave_tree_unchanged(self):
        self.write(self.module, "# mine\n")
        original = self.snapshot()
        self.assertIn("--overwrite-adapter", self.run_cli(fail=True))
        self.assertEqual(original, self.snapshot())
        self.write(self.frontend, "def changed(): pass\n")
        original = self.snapshot()
        self.run_cli("--overwrite-adapter", fail=True)
        self.assertEqual(original, self.snapshot())

    def test_ambiguous_package_needs_explicit_path(self):
        other = self.root / "other/xds"
        shutil.copytree(self.package, other)
        self.assertIn("--package", self.run_cli(fail=True))
        self.run_cli("--package", str(self.package.relative_to(self.root)))
        self.assertTrue(self.module.exists())
        self.assertFalse((other / "hs_capture").exists())

    def test_rollback_and_symlink_guard(self):
        original = self.snapshot()
        replace = sync_xds.replace

        def fail_once(path, data):
            if path == self.module:
                raise OSError("synthetic error")
            replace(path, data)

        with patch.object(sync_xds, "replace", fail_once):
            self.run_cli(fail=True)
        self.assertEqual(original, self.snapshot())
        self.assertFalse(self.module.parent.exists())
        self.module.parent.mkdir()
        self.module.symlink_to(self.package / "__init__.py")
        self.assertIn("符号链接", self.run_cli("--overwrite-adapter", fail=True))

    def test_chart_opt_in_preserves_values(self):
        for name, source in [
            ("fe-deployment.yaml", "hs-frontend.patch"),
            ("raycluster-cluster.yaml", "hs-dataset.patch"),
        ]:
            diff = (sync_xds.adapter.HERE / sync_xds.CHART / source).read_text()
            context = "".join(
                line[1:] for line in diff.splitlines(keepends=True) if line.startswith(" ")
            )
            self.write(self.chart / "templates" / name, context)
        self.run_cli()
        template = self.chart / "templates/fe-deployment.yaml"
        self.assertNotIn("hs-control", template.read_text())
        self.assertIn("2 个文件", self.run_cli("--with-chart"))
        self.assertIn("hs-control", template.read_text())
        # Simulate the previous release, with mounts but no global defaults.
        upgraded = {}
        for path in (self.chart / "templates").glob("*.yaml"):
            upgraded[path] = path.read_text()
            lines = upgraded[path].splitlines(keepends=True)
            start = next(i for i, line in enumerate(lines) if "$hs := $.Values.global.storage" in line)
            end = next(i for i, line in enumerate(lines) if "$values = mergeOverwrite" in line)
            del lines[start:end + 2]
            path.write_text("".join(lines))
        self.assertEqual(len(upgraded), 2)
        self.assertIn("2 个文件", self.run_cli("--with-chart"))
        for path, content in upgraded.items():
            self.assertEqual(path.read_text(), content)
        expected = template.read_bytes()
        partial = template.read_text().splitlines(keepends=True)
        start = next(i for i, line in enumerate(partial) if "with $values.hsDataset" in line)
        del partial[start:start + 4]
        template.write_text("".join(partial))
        self.assertIn("1 个文件", self.run_cli("--with-chart"))
        self.assertEqual(template.read_bytes(), expected)
        self.assertIn("无需修改", self.run_cli("--with-chart"))
        self.assertEqual((self.chart / "values.yaml").read_text(), "existing: true\n")

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
            cwd=self.root,
        )

    def init_branch(self):
        self.git("init", "-q", "-b", "feature/hs")
        self.git("add", ".")
        self.git("commit", "-qm", "XDS branch")

    def test_committed_fork_is_replaced_and_uncommitted_result_is_reported(self):
        self.run_cli()
        latest = self.module.read_bytes()
        self.write(self.module, "# independently implemented version\n")
        self.init_branch()
        commit = self.git("rev-parse", "HEAD")
        preview = self.run_cli("--branch", "feature/hs", "--dry-run")
        self.assertIn("feature/hs", preview)
        self.assertIn("提交内容有差异", preview)
        self.assertIn("预览变更 1 个文件", preview)
        self.assertEqual(self.git("status", "--porcelain"), b"")
        self.run_cli("--branch", "feature/hs")
        self.assertEqual(latest, self.module.read_bytes())
        self.assertIn("尚未提交", self.run_cli())
        self.assertEqual(self.git("rev-parse", "HEAD"), commit)
        self.assertFalse(self.git("diff", "--cached", "--name-only"))
        self.git("commit", "-qam", "Update adapter")
        self.assertIn("有 0 个文件不同", self.run_cli())

    def test_registration_markers_alone_do_not_prove_matching_implementation(self):
        self.run_cli()
        registry = self.registry / "patch_registration.py"
        self.write(registry, registry.read_text().replace("        register()", "        wrong()"))
        self.init_branch()
        self.run_cli(fail=True)
        self.assertEqual(self.git("status", "--porcelain"), b"")

    def test_wrong_branch_and_local_edits_block_sync(self):
        self.write(self.module, "# committed\n")
        self.init_branch()
        self.assertIn("预期为", self.run_cli("--branch", "different", fail=True))
        self.write(self.module, "# edited locally\n")
        self.assertIn("未提交修改", self.run_cli(fail=True))
        self.git("add", ".")
        self.write(self.module, "# committed\n")
        self.assertIn("未提交修改", self.run_cli(fail=True))
        self.assertFalse((self.engine / "hidden_states_patch.py").exists())

    def test_previous_release(self):
        if not (sync_xds.ROOT / ".git").exists():
            self.skipTest("Needs adapter Git history")
        previous = subprocess.run(
            ["git", "show", "bd37566:xds/hs_capture/api.py"], cwd=sync_xds.ROOT, capture_output=True
        )
        if previous.returncode:
            self.skipTest("Previous release unavailable in shallow clone")
        self.run_cli()
        self.module.write_bytes(previous.stdout)
        self.assertIn("1 个文件", self.run_cli())
        self.assertIn("/hidden-states/start", self.module.read_text())
