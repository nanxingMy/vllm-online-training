FROM swr.cn-southwest-2.myhuaweicloud.com/dataartsfabric/xds:master_bnt3_deepseek.20261207180827.BNT3.x86_64@sha256:a7c04d5318c3ca6d3205d89002d6624490d24ed0e247550c6267f50b3b959aa6
# Set per model at launch. An empty directory keeps capture disabled.
ENV VLLM_HS_DIR="" VLLM_HS_LAYERS=""
COPY xds/hs_capture/__init__.py xds/hs_capture/config.py xds/hs_capture/writer.py xds/hs_capture/xds_hs.py /usr/local/lib/python3.12/dist-packages/hs_capture/
USER root
RUN --mount=type=bind,source=deploy/patch.py,target=/tmp/hs_patch.py python3 -B /tmp/hs_patch.py /usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_runner.py
USER service
