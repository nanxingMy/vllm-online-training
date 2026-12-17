"""Generate the five package files for a supported XDS runtime source tree."""

import argparse
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER = Path("vllm/v1/worker/gpu/model_runner.py")
SUPPORTED = "25d555c2d2b7d25bea48bba4696d47f343a228eab29ef2631f231d60128817f2"


def prepare(packages: Path, output: Path) -> None:
    if not (packages / "xds/__init__.py").is_file():
        raise ValueError("Expected a package root containing xds and vllm")
    source = (packages / RUNNER).read_bytes()
    if hashlib.sha256(source).hexdigest() != SUPPORTED:
        raise ValueError("Unsupported vLLM runner revision")
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "packages"
        target = stage / RUNNER
        target.parent.mkdir(parents=True)
        target.write_bytes(source)
        with (HERE / RUNNER.with_suffix(".py.patch")).open("rb") as diff:
            subprocess.run(["patch", "-s", "-F0", "-p1"], cwd=stage, stdin=diff, check=True)
        if target.read_bytes() != (HERE / RUNNER).read_bytes():
            raise ValueError("Patched runner differs from the checked-in package file")
        package = stage / "xds/hs_capture"
        package.mkdir(parents=True)
        for module in ("__init__.py", "config.py", "writer.py", "xds_hs.py"):
            shutil.copyfile(HERE / "hs_capture" / module, package / module)
        for path in stage.rglob("*.py"):
            compile(path.read_bytes(), str(path.relative_to(stage)), "exec")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", type=Path, help="Parent of the xds and vllm packages")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    prepare(args.packages, args.output)
