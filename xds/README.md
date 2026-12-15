# XDS 可选 Hidden States 采集

本目录按已核对的 vLLM 安装路径和 xds-cluster 1.0.20 Chart 组织。XDS 内部仓库的构建目录尚未核实，下面的路径分别相对于镜像构建上下文、vLLM 源码根和 Chart 根。请按表合入，避免把补丁文件本身放进 Helm 的 templates 目录。

| 本目录文件 | 合入位置和方式 |
|---|---|
| `hs_capture/{__init__,config,writer,xds_hs}.py` | 新增到镜像构建上下文的 `hs_capture/`。分别提供包入口、配置、异步写盘和模型适配 |
| [model_runner.py.patch](vllm/v1/worker/gpu/model_runner.py.patch) | 应用到 `vllm/v1/worker/gpu/model_runner.py`，只涉及加载、执行、采样三处 |
| [Dockerfile.fragment](Dockerfile.fragment) | 合入最终镜像的 Dockerfile，放在安装已打补丁的 vLLM 之后。保留原用户和启动入口 |
| [values.fragment.yaml](xds-cluster/values.fragment.yaml) | 按 name 将两项合并到 `xds-cluster/values.yaml`，默认均为空 |
| [raycluster-cluster.yaml.patch](xds-cluster/templates/raycluster-cluster.yaml.patch) | 仅在缺少共享挂载且使用默认 TE 挂载时应用到 Chart 副本 |
| [隔离测试](tests/hs_capture/test_capture_isolation.py) | 放入测试目录，运行镜像无需携带 |

## 单独提取 XDS 文件

在 vllm-online-training 仓库根目录执行以下命令，导出的目录包含采集源码、补丁、配置、测试和本说明。无需复制 Web 服务或训练工具。

```bash
git archive --format=tar.gz --prefix=xds/ -o xds-integration.tar.gz HEAD:xds
```

## 1. 合入推理代码

在本目录执行，先设置 VLLM_SRC 指向实际用于构建 wheel 的 vLLM 工作树。补丁对应已核对的 XDS DeepSeek 镜像。版本不同需重新核对辅助层接口、层号、分片和投机解码返回值。

```bash
set -eu
runner=vllm/v1/worker/gpu/model_runner.py
echo "25d555c2d2b7d25bea48bba4696d47f343a228eab29ef2631f231d60128817f2  ${VLLM_SRC:?}/$runner" | sha256sum -c -
git -C "$VLLM_SRC" apply --check "$PWD/$runner.patch"
git -C "$VLLM_SRC" apply "$PWD/$runner.patch"
python3 -m unittest discover -s tests/hs_capture
```

测试依赖 torch 和 safetensors。重建并安装修改后的 vLLM，再合入镜像片段。片段使用已核对的 Python 3.12 dist-packages 路径，其他镜像请按实际解释器调整。若直接从原始镜像派生，可用本项目根目录的 Dockerfile 自动打补丁，两种路径只选其一。根目录的 hs_capture 是兼容原导入路径的符号链接。

## 2. 配置业务实例

[启用示例](xds-cluster/values.enabled.example.yaml) 保留了现场的 keepalive 配置。在 card 模式下，将以下条目合并到 `workerGroups.taskExecutorGroup-card.containerEnv`，保留已有项。Helm 会整体替换列表，不能直接用片段覆盖。检查 Prefill 和 Decode 的 containerEnvOverrides。

```yaml
- name: VLLM_HS_DIR
  value: "/mnt/mtp/sfs/n30008093/hidden-states"
- name: VLLM_HS_LAYERS
  value: "36,37,38,last"
```

目录留空时 runner 不导入采集模块。开启后按 1 起始的辅助层边界采集，last 取模型深度，示例要求深度大于 38。层号留空时深度至少 26 的模型默认采集 8、16、26，较浅模型采集最后一层。修改环境变量后由业务方按原流程重启。

本目录的 Dockerfile 片段默认设置 `VLLM_HS_MARKED_ONLY=1`。共享服务使用根目录派生镜像时需显式设置该值。网关必须把采集请求的 ID 传到 worker，形如 `hs_` 后接 32 位小写十六进制字符。先验证普通请求无落盘、标记请求有落盘。请求 ID 只能用于筛选，网关还需限制谁能设置标记。

若容器已可写共享目录，跳过挂载补丁。否则确认各节点已挂载同一 SFS 并预建可写子目录，再在本目录执行，CHART 指向 Chart 副本。

```bash
patch --dry-run -F0 -d "${CHART:?}" -p1 < xds-cluster/templates/raycluster-cluster.yaml.patch
patch -F0 -d "$CHART" -p1 < xds-cluster/templates/raycluster-cluster.yaml.patch
```

使用业务原有参数执行 helm template，检查启用时各 TE 容器的环境变量和路径，关闭时不新增挂载。自定义挂载沿用业务存储方案。

## 3. 验收与回退

- 目前支持生成模型、PP=PCP=DCP=1、关闭快速 KV 共享且模型提供原生辅助层接口。每个 TP 组仅 rank 0 写入 `VLLM_HS_DIR/spool/`。Web 和训练程序独立部署。
- 先在测试实例检查原投机解码层的顺序和输出。采集初始化失败时尝试恢复原层配置。执行阶段先保留投机解码所需的张量，再选择采集层。停用采集后继续按原顺序分流，避免运行中更改模型输出布局。
- 队列满时丢弃采集批次，写入异常记日志。标记筛选控制落盘范围，启用辅助层和数据复制仍有开销。对比开关前后的首 token 延迟、吞吐、显存和丢弃计数，逐模型验收。
- 清空 VLLM_HS_DIR 并按原流程重启即可关闭。需要完全回退时恢复原镜像和原 Chart 配置。


## 4. 故障隔离边界

在线写入连续发生 3 次拷贝、提交或存储错误后，当前 writer 停止接收新批次，成功写入会重置连续失败计数。队列满时仅丢弃当前批次。采集选择或提交入口出现未处理异常时，runner 停用该采集入口。后台线程退出最多等待 1 秒，超时允许丢失剩余数据。排障后由业务方重启实例恢复采集。

同一进程共享模型、显存、CUDA 上下文和通信组。进程被系统终止、设备故障、模型不再提供原生投机解码张量或跨 rank 输出不一致时，Python 异常处理无法保证推理继续。上线前需在隔离实例验证各 rank 输出、压力下的显存余量、采集故障时的推理结果和延迟。
