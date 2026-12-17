"""Build an installed-package overlay for the XDS hidden states plugin."""

import argparse
import configparser
import io
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLUGIN = Path("vllm_xds_engine/hidden_states_patch.py")
GROUP = "vllm.general_plugins"
NAME = "xds_hidden_states"
ENTRY = "vllm_xds_engine.hidden_states_patch:register"


def overlay(metadata_path, metadata):
    """Preserve the wheel's existing entry points, including xds.backend."""
    entries = configparser.ConfigParser(interpolation=None)
    entries.optionxform = str
    entries.read_string(metadata.decode())
    if not entries.has_section(GROUP):
        entries.add_section(GROUP)
    if entries.has_option(GROUP, NAME) and entries[GROUP][NAME] != ENTRY:
        raise ValueError(f"Conflicting entry point {NAME}")
    entries[GROUP][NAME] = ENTRY
    output = io.StringIO()
    entries.write(output)
    files = {metadata_path: output.getvalue().encode(), PLUGIN: (HERE / PLUGIN).read_bytes()}
    for module in ("__init__.py", "config.py", "writer.py", "xds_hs.py"):
        files[Path("xds/hs_capture") / module] = (HERE / "hs_capture" / module).read_bytes()
    return files


def prepare(packages: Path, output: Path) -> None:
    if not all((packages / name / "__init__.py").is_file() for name in ("xds", "vllm_xds_engine")):
        raise ValueError("Expected an installed package root containing xds and vllm_xds_engine")
    (metadata,) = packages.glob("vllm_xds_engine-*.dist-info/entry_points.txt")
    if output.exists():
        raise FileExistsError(output)
    files = overlay(metadata.relative_to(packages), metadata.read_bytes())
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
