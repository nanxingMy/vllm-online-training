FROM swr.cn-southwest-2.myhuaweicloud.com/dataartsfabric/xds:master_bnt3_deepseek.20261207180827.BNT3.x86_64@sha256:a7c04d5318c3ca6d3205d89002d6624490d24ed0e247550c6267f50b3b959aa6
COPY patch.py assemble.py test_capture.py /opt/hidden-states/
COPY xds_hs.py /usr/local/lib/python3.12/dist-packages/
USER root
RUN python3 /opt/hidden-states/patch.py /usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_runner.py
USER service
