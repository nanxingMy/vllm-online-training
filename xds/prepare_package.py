"""Prepare an overlay for the installed XDS packages in a model image."""

import argparse
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = Path("vllm_xds_engine/hidden_states_patch.py")
ENGINE_SOURCE = HERE / "vllm_xds/vllm_xds_engine" / ENGINE
PATCH = HERE / "vllm_xds/vllm_xds_patch/register_hidden_states.patch"
REGISTRIES = (
    Path("vllm_xds_patch/patch/__init__.py"),
    Path("vllm_xds_patch/patch_registration.py"),
)


def overlay(sources):
    """Patch copies of this image's registries, preserving its existing XDS patches."""
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for path in REGISTRIES:
            target = stage / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(sources[path])
        command = ["patch", "--batch", "--fuzz=0", "-p3", "-i", str(PATCH)]
        # A source-built image may already have both registration changes.
        if subprocess.run(
            [*command, "--dry-run", "--reverse", "--force"], cwd=stage, capture_output=True
        ).returncode:
            subprocess.run([*command, "--forward"], cwd=stage, check=True, stdout=subprocess.PIPE)
        files = {path: (stage / path).read_bytes() for path in REGISTRIES}
    files[ENGINE] = ENGINE_SOURCE.read_bytes()
    for module in ("__init__.py", "config.py", "writer.py", "xds_hs.py"):
        files[Path("xds/hs_capture") / module] = (HERE / "hs_capture" / module).read_bytes()
    return files


def prepare(packages: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    files = overlay({path: (packages / path).read_bytes() for path in REGISTRIES})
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
