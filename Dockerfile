FROM swr.cn-southwest-2.myhuaweicloud.com/dataartsfabric/xds:master_bnt3_deepseek.20261207180827.BNT3.x86_64@sha256:a7c04d5318c3ca6d3205d89002d6624490d24ed0e247550c6267f50b3b959aa6
# Set per model at launch. An empty directory keeps capture disabled.
ENV VLLM_HS_DIR="" VLLM_HS_LAYERS=""
USER root
RUN --mount=type=bind,source=xds/hs_capture,target=hs-src --mount=type=bind,source=deploy/patch.py,target=hs-patch.py python3 -B - <<'PYTHON'
from importlib.util import find_spec
from pathlib import Path
from shutil import copyfile

vllm = Path(find_spec("vllm").origin).parent
target = Path(find_spec("xds").origin).parent / "hs_capture"
target.mkdir(exist_ok=True)
for module in ("__init__.py", "config.py", "writer.py", "xds_hs.py"):
    copyfile(Path("hs-src") / module, target / module)
from runpy import run_path
run_path("hs-patch.py")["patch"](vllm / "v1/worker/gpu/model_runner.py")
PYTHON
USER service
