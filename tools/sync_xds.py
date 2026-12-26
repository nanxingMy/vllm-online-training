"""Synchronize the optional capture adapter into an XDS source checkout."""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "xds"))
import prepare_package as adapter  # noqa: E402

sys.path.pop(0)

CHART = Path("deploy_template/xds_template/k8s/xds-cluster")
SKIP = {".git", ".venv", "__pycache__", "node_modules", "build", "dist"}


def locate(root, override, markers, flag):
    """Resolve exactly one source directory, never an installed package via a symlink."""

    def matches(path):
        return all((path / marker).is_file() for marker in markers)

    if override is not None:
        path = root / override
        if override.is_absolute() or ".." in override.parts or not matches(path):
            raise ValueError(f"请核对 {flag}，需要包含 {markers[0]} 的相对目录")
        return path
    candidates = []
    for base, dirs, _ in os.walk(root):
        dirs[:] = [name for name in dirs if name not in SKIP]
        if matches(Path(base)):
            candidates.append(Path(base))
    if len(candidates) != 1:
        names = ", ".join(str(p.relative_to(root)) for p in candidates) or "未找到"
        raise ValueError(f"{markers[0]} 匹配结果为 {names}，请用 {flag} 指定目录")
    return candidates[0]


def read(root, path):
    path.relative_to(root)
    if path.resolve() != path:
        raise ValueError(f"拒绝通过符号链接写入 {path.relative_to(root)}")
    return path.read_bytes() if path.exists() else None


class TargetBranch:
    """Compare the selected checkout to its pinned commit without touching the index."""

    def __init__(self, root, expected):
        self.root = root
        self.commit = None
        self.pending = []
        if not any((p / ".git").exists() for p in (root, *root.parents)):
            if expected:
                raise ValueError("目标目录不在 Git 仓库中，无法核对分支")
            print("目标没有 Git 历史，仅检查工作区文件")
            return
        self.branch = self.git("branch", "--show-current").decode().strip()
        if expected and self.branch != expected:
            raise ValueError(f"目标当前分支为 {self.branch or 'detached HEAD'}，预期为 {expected}")
        self.commit = self.git("rev-parse", "--verify", "HEAD").decode().strip()
        print(f"目标分支 {self.branch or 'detached HEAD'}，提交 {self.commit[:12]}")

    def git(self, *args):
        return subprocess.run(
            ["git", "--literal-pathspecs", *args], cwd=self.root, capture_output=True, check=True
        ).stdout

    def compare(self, path, old, desired):
        if not self.commit:
            return False
        name = path.relative_to(self.root).as_posix()
        entry = self.git("ls-tree", "-z", self.commit, "--", name)
        committed = None
        if entry:
            mode, kind, oid = entry.split(b"\t", 1)[0].split()
            if kind != b"blob" or mode not in (b"100644", b"100755"):
                raise ValueError(f"目标提交中的文件类型不安全 {name}")
            committed = lf(self.git("cat-file", "blob", oid.decode()))
        if committed != desired:
            self.pending.append(name)
            print("提交中缺少" if committed is None else "提交内容有差异", name)
        current = lf(old) if old is not None else None
        if current != desired:
            staged = self.git("diff", "--cached", "--name-only", "-z", self.commit, "--", name)
            if staged or (committed is not None and current != committed):
                raise ValueError(f"{name} 有未提交修改，请先保存或合并，未覆盖")
        return committed is not None

    def verify(self):
        if self.commit and (
            self.git("rev-parse", "--verify", "HEAD").decode().strip() != self.commit
            or self.git("branch", "--show-current").decode().strip() != self.branch
        ):
            raise ValueError("预检期间目标分支或提交发生变化，请重试")


def known_version(source, data):
    """Recognize unmodified files from earlier adapter revisions, including CRLF checkouts."""
    name = source.relative_to(ROOT).as_posix()
    if (ROOT / ".git").exists() and shutil.which("git"):
        revisions = subprocess.run(
            ["git", "rev-list", "--objects", "HEAD", "--", name],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    else:
        # Standalone distributions can carry the same Git object list without the repo.
        history = adapter.HERE / "adapter-history.txt"
        if not history.is_file():
            return False
        revisions = history.read_text(encoding="utf-8")
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
    return f"{blob} {name}" in revisions.splitlines()


def lf(data):
    return data.replace(b"\r\n", b"\n")


def apply_hunks(cwd, strip, patch):
    """Replay each independent insertion from our adapter diffs in the staging tree."""
    data = lf(patch.read_bytes())
    sections = re.split(rb"(?m)^(?=diff --git |--- a/)", data)
    count = 0
    with tempfile.TemporaryDirectory() as temp:
        part = Path(temp) / patch.name
        for section in sections:
            if not section.startswith(b"--- a/"):
                continue
            header, *hunks = re.split(rb"(?m)^(?=@@ -)", section)
            if (
                not hunks
                or len(header.splitlines()) != 2
                or not header.splitlines()[1].startswith(b"+++ b/")
            ):
                raise ValueError(f"无法识别补丁 {patch.name}")
            for hunk in hunks:
                if b"\n-" in hunk:
                    raise ValueError(f"{patch.name} 包含删除操作，需手动检查")
                part.write_bytes(header + hunk)
                adapter.apply_patch(cwd, strip, part)
                count += 1
    if count == 0:
        raise ValueError(f"补丁为空或格式不匹配 {patch.name}")


def plan(args, branch):
    root = args.target.resolve(strict=True)
    vllm = locate(
        root,
        args.vllm_xds,
        [
            Path("vllm_xds_patch") / adapter.REGISTRIES[0],
            Path("vllm_xds_engine") / adapter.SERVING[0],
        ],
        "--vllm-xds",
    )
    package = locate(
        root, args.package, ["frontend/frontend_executor.py", "__init__.py"], "--package"
    )
    locations = {
        "xds": package,
        "vllm_xds_patch": vllm / "vllm_xds_patch/vllm_xds_patch",
        "vllm_xds_engine": vllm / "vllm_xds_engine/vllm_xds_engine",
    }

    def target(key):
        return locations[key.parts[0]].joinpath(*key.parts[1:])

    sources = {}
    for key in (*adapter.REGISTRIES, *adapter.SERVING, adapter.FRONTEND):
        data = read(root, target(key))
        if data is None:
            raise ValueError(f"缺少 {target(key).relative_to(root)}")
        sources[key] = lf(data)
    files = adapter.overlay(sources, patcher=apply_hunks, verify_registration=True)
    for key, marker in (
        (adapter.REGISTRIES[0], b'manager.register("XDSHiddenStates",'),
        (adapter.REGISTRIES[1], b"class XDSHiddenStates:"),
        (adapter.REGISTRIES[1], b"_apply_patch_safely(XDSHiddenStates)"),
        (adapter.SERVING[0], b"attach(self)"),
        (adapter.SERVING[1], b"recorder.observe("),
        (adapter.FRONTEND, b"app.include_router(capture_router,"),
    ):
        if files[key].count(marker) != 1:
            raise ValueError(f"注册点缺失或重复，请核对 {target(key).relative_to(root)}")
    changes = {}

    def add(path, data, source=None):
        old = read(root, path)
        data = lf(data)
        tracked = branch.compare(path, old, data)
        if old is not None:
            if lf(old) == data:
                return
            if (
                source
                and not tracked
                and not args.overwrite_adapter
                and not known_version(source, lf(old))
            ):
                raise ValueError(
                    f"{path.relative_to(root)} 有自定义内容，确认后可用 --overwrite-adapter 覆盖"
                )
            if b"\r\n" in old:
                data = data.replace(b"\n", b"\r\n")
        if path.suffix == ".py":
            compile(data, str(path.relative_to(root)), "exec")
        changes[path] = old, data

    for key, data in files.items():
        source = None
        if key not in sources:
            source = (
                adapter.ENGINE_SOURCE
                if key == adapter.ENGINE
                else adapter.HERE / "hs_capture" / key.name
            )
        add(target(key), data, source)
    if args.with_chart:
        base = locate(
            root,
            args.chart,
            ["templates/raycluster-cluster.yaml", "templates/fe-deployment.yaml"],
            "--chart",
        )
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            (stage / "templates").mkdir()
            for name, patch in (
                ("raycluster-cluster.yaml", "hs-dataset.patch"),
                ("fe-deployment.yaml", "hs-frontend.patch"),
            ):
                key = Path("templates") / name
                (stage / key).write_bytes(lf(read(root, base / key)))
                apply_hunks(stage, "-p5", adapter.HERE / CHART / patch)
                add(base / key, (stage / key).read_bytes())
    return changes


def replace(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_bytes(data)
        if path.exists():
            shutil.copymode(path, tmp)
        else:
            tmp.chmod(0o644)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def sync(args):
    root = args.target.resolve(strict=True)
    branch = TargetBranch(root, args.branch)
    changes = plan(args, branch)
    branch.verify()
    if branch.commit:
        print(f"当前提交与同步结果有 {len(branch.pending)} 个文件不同")
    for path, (old, _) in changes.items():
        print("新增" if old is None else "更新", path.relative_to(root))
    if args.dry_run or not changes:
        if not changes and branch.pending:
            print("工作区已同步，分支尚未提交这些差异")
        else:
            print(f"预览变更 {len(changes)} 个文件" if changes else "已同步，无需修改")
        return
    written = []
    created = set()
    try:
        for path, (old, data) in changes.items():
            if read(root, path) != old:
                raise ValueError(f"检查后文件发生变化 {path.relative_to(root)}")
            parent = path.parent
            while not parent.exists():
                created.add(parent)
                parent = parent.parent
            replace(path, data)
            written.append(path)
    except BaseException:
        for path in reversed(written):
            old, new = changes[path]
            if read(root, path) == new:
                if old is None:
                    path.unlink()
                else:
                    replace(path, old)
        for directory in sorted(created, key=lambda d: len(d.parts), reverse=True):
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()
        raise
    print(f"同步完成，已写入 {len(written)} 个文件")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True, help="XDS 源码仓根目录")
    parser.add_argument("--branch", help="校验目标分支名，分支不匹配时退出，不切换分支")
    parser.add_argument("--dry-run", action="store_true", help="只预览变更")
    parser.add_argument("--package", type=Path, help="xds Python 包目录，相对目标根目录")
    parser.add_argument("--vllm-xds", type=Path, help="vllm_xds 目录，相对目标根目录")
    parser.add_argument("--with-chart", action="store_true", help="同时合入两个 Helm 挂载模板补丁")
    parser.add_argument("--chart", type=Path, help="Chart 目录，相对目标根目录")
    parser.add_argument(
        "--overwrite-adapter", action="store_true", help="允许替换有自定义内容的适配模块"
    )
    args = parser.parse_args(argv)
    if args.chart and not args.with_chart:
        parser.error("--chart 需要搭配 --with-chart")
    if not shutil.which("patch"):
        parser.error("请安装 GNU patch 后重试")
    try:
        sync(args)
    except subprocess.CalledProcessError as exc:
        details = exc.stdout or exc.stderr or str(exc)
        if isinstance(details, bytes):
            details = details.decode(errors="replace")
        parser.exit(1, f"同步失败，请检查补丁上下文或 Git 历史。\n{details}\n")
    except (OSError, ValueError, SyntaxError) as exc:
        parser.exit(1, f"同步失败，{exc}\n")


if __name__ == "__main__":
    main()
