FROM swr.cn-southwest-2.myhuaweicloud.com/dataartsfabric/xds:master_bnt3_deepseek.20261207180827.BNT3.x86_64@sha256:a7c04d5318c3ca6d3205d89002d6624490d24ed0e247550c6267f50b3b959aa6
# Set per model at launch. An empty directory keeps capture disabled.
ENV VLLM_HS_DIR="" VLLM_HS_LAYERS=""
USER root
RUN --mount=type=bind,source=xds,target=hs-build python3 -B - <<'PYTHON'
from importlib.util import find_spec
from pathlib import Path
from runpy import run_path
from shutil import copyfile
from tempfile import TemporaryDirectory

root = Path(find_spec("vllm_xds_engine").origin).parent.parent
with TemporaryDirectory() as tmp:
    output = Path(tmp) / "overlay"
    run_path("hs-build/prepare_package.py")["prepare"](root, output)
    for source in output.rglob("*"):
        if source.is_file():
            target = root / source.relative_to(output)
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, target)
PYTHON
USER service
