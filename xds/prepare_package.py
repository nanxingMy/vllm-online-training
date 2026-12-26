"""Prepare an overlay for the installed XDS packages in a model image."""

import argparse
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = Path("vllm_xds_engine/hidden_states_patch.py")
ENGINE_SOURCE = HERE / "vllm_xds/vllm_xds_engine" / ENGINE
PATCH = HERE / "vllm_xds/vllm_xds_patch/register_hidden_states.patch"
FRONTEND = Path("xds/frontend/frontend_executor.py")
FRONTEND_PATCH = HERE / "frontend/register_capture.patch"
DATASET_PATCH = HERE / "vllm_xds/vllm_xds_engine/register_dataset.patch"
SERVING = (
    Path("vllm_xds_engine/task_executor/vllm_inference_task_executor.py"),
    Path("vllm_xds_engine/entrypoints/openai/chat_completion/serving.py"),
)
REGISTRIES = (
    Path("vllm_xds_patch/patch/__init__.py"),
    Path("vllm_xds_patch/patch_registration.py"),
)


def apply_patch(cwd, strip, patch):
    """Apply once to a temporary staging tree. Never fuzz context lines."""
    command = ["patch", "--batch", "--fuzz=0", strip, "-i", str(patch)]
    if subprocess.run(
        [*command, "--dry-run", "--reverse", "--force"], cwd=cwd, capture_output=True
    ).returncode:
        subprocess.run([*command, "--forward"], cwd=cwd, check=True, stdout=subprocess.PIPE)


def overlay(sources, *, patcher=apply_patch, verify_registration=False):
    """Patch copies of this image's registries, preserving its existing XDS patches."""
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        inputs = (*REGISTRIES, FRONTEND) if FRONTEND in sources else REGISTRIES
        if any(path in sources for path in SERVING):
            inputs += SERVING
        for path in inputs:
            target = stage / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(sources[path])
        patches = [(stage / "xds", "-p1", FRONTEND_PATCH)] if FRONTEND in sources else []
        if SERVING[0] in sources:
            patches.append((stage, "-p1", DATASET_PATCH))
        ray, spawn = (sources[path] for path in REGISTRIES)
        # Source-built XDS releases also register this plugin at other valid locations.
        registered = (
            b'"XDSHiddenStates",' in ray
            and b'manager.register("XDSHiddenStates", XDSHiddenStates)' in ray
            and b"from vllm_xds_engine.hidden_states_patch import register" in spawn
            and b"_apply_patch_safely(XDSHiddenStates)" in spawn
        )
        if verify_registration or not registered:
            patches.append((stage, "-p3", PATCH))
        for cwd, strip, patch in patches:
            patcher(cwd, strip, patch)
        files = {path: (stage / path).read_bytes() for path in inputs}
    files[ENGINE] = ENGINE_SOURCE.read_bytes()
    for module in (
        "__init__.py",
        "api.py",
        "config.py",
        "control.py",
        "writer.py",
        "xds_hs.py",
        "dataset.py",
        "replay.py",
    ):
        files[Path("xds/hs_capture") / module] = (HERE / "hs_capture" / module).read_bytes()
    return files


def prepare(packages: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    sources = {path: (packages / path).read_bytes() for path in REGISTRIES}
    for path in (FRONTEND, *SERVING):
        if (packages / path).is_file():
            sources[path] = (packages / path).read_bytes()
    files = overlay(sources)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "packages"
        for relative, data in files.items():
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", type=Path, help="Installed Python package root")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    prepare(args.packages, args.output)
