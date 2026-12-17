# XDS 可选 Hidden States 采集

在 236 集群的 DeepSeek 与 GLM TaskExecutor 容器中，Python 3.12 的包目录同时包含 `xds/` 和 `vllm/`。新增的采集模块作为 `xds.hs_capture` 子包随 XDS 安装。两个镜像的 `opt/xds/script` 存放运维脚本。以下路径分别相对于 Python 包目录和镜像构建上下文。

| 已取样的运行镜像 | Chart 来源 | 核验结果 |
|---|---|---|
| `master_bnt3_deepseek.20261214155315.BNT3.x86_64` | Helm release `xds-cluster` | 3 个运行中的 TE 使用同一镜像摘要，Prefill runner 与补丁要求的源文件摘要相同 |
| `master_bnt3_glm.20261216222345.BNT3.x86_64` | Helm release `xds`，镜像也携带 `opt/deploy_template/xds_template/k8s/xds-cluster` | 13 个运行中的 TE 使用同一镜像摘要，Prefill runner 与 DeepSeek 一致。取样的 GLM Prefill 使用 PP0 和 PP1，当前采集器要求 PP=1，会跳过这类实例 |

## 1. 直接合入 XDS 出包

仓库中的 [完整 runner](vllm/v1/worker/gpu/model_runner.py) 已包含 [同目录补丁](vllm/v1/worker/gpu/model_runner.py.patch)。出包时可直接复制完整文件。四个采集模块位于 [hs_capture/](hs_capture/)。

236 上已根据两套 Pod 的原始文件生成相同的 `xds-package-overlay/`。目录内容与 Python 包根目录对齐。

```text
xds-package-overlay/
├── xds/hs_capture/
│   ├── __init__.py
│   ├── config.py
│   ├── writer.py
│   └── xds_hs.py
└── vllm/v1/worker/gpu/model_runner.py
```

将 `xds/hs_capture/` 放入 XDS 工程中含 `xds/__init__.py` 的 Python 包，再将 `model_runner.py` 合入实际用于构建 vLLM 的同名路径。若构建系统在镜像中分别安装两个 wheel，分别出包并确认最终镜像带上这五个文件。其余模型、训练和 Web 代码沿用现有工程。两套取样镜像的原始 runner 摘要均为 `25d555c2d2b7d25bea48bba4696d47f343a228eab29ef2631f231d60128817f2`。

也可以基于同版本源码重新生成这五个文件。在本项目根目录执行，输入为同时包含 xds 和 vllm 两个 Python 包的父目录，输出为一个新目录。

```bash
python3 xds/prepare_package.py "$PACKAGE_ROOT" xds-package-overlay
```

在出包后的镜像中验证 Python 实际加载的模块与 runner 接入点。

```bash
python3 -B - <<'PYTHON'
import inspect
from xds.hs_capture.xds_hs import configure
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
assert "from xds.hs_capture.xds_hs import configure" in inspect.getsource(GPUModelRunner.load_model)
print(configure.__module__)
PYTHON
```

236 上的 DeepSeek 两个 Prefill 和一个 Decode 实例均已加载这五个文件，逐文件 SHA-256 一致。一次保留采集标记的 XDS 内部请求产生 7 个分片，导出完整 BF16 样本，形状为 `[51, 4, 5120]`，层号为 `[36, 37, 38, 40]`。同环境普通 HTTP 入口会重新生成请求 ID，开启按标记采集时，该入口的验证请求产生 0 个匹配分片。

## 2. 配置业务实例

[启用示例](deploy_template/xds_template/k8s/xds-cluster/values.enabled.example.yaml) 保留了现场的 keepalive 配置。在 card 模式下，将以下条目合并到 `workerGroups.taskExecutorGroup-card.containerEnv`，保留已有项。Helm 会整体替换列表，不能直接用片段覆盖。检查 Prefill 和 Decode 的 containerEnvOverrides。

```yaml
- name: VLLM_HS_DIR
  value: "${VLLM_HS_DIR}"
- name: VLLM_HS_LAYERS
  value: "36,37,38,last"
```

Helm 不会展开环境变量。先把示例占位符替换为部署方指定的实际目录。目录留空时 runner 不导入采集模块。开启后按 1 起始的辅助层边界采集，last 取模型深度，示例要求深度大于 38。层号留空时深度至少 26 的模型默认采集 8、16、26，较浅模型采集最后一层。修改环境变量后由业务方按原流程重启。

共享服务应在现有启动配置中显式设置 `VLLM_HS_MARKED_ONLY=1`。网关必须把采集请求的 ID 传到 worker，形如 `hs_` 后接 32 位小写十六进制字符。先验证普通请求无落盘、标记请求有落盘。请求 ID 只能用于筛选，网关还需限制谁能设置标记。

将配置传给 Prefill 和 Decode 的工作容器。输出目录使用容器内已有的可写位置。

## 3. 验收与回退

- 目前支持生成模型、PP=PCP=DCP=1、关闭快速 KV 共享且模型提供原生辅助层接口。每个 TP 组仅 rank 0 写入 `VLLM_HS_DIR/spool/`。Web 和训练程序独立部署。
- 先在测试实例检查原投机解码层的顺序和输出。采集初始化失败时尝试恢复原层配置。执行阶段先保留投机解码所需的张量，再选择采集层。停用采集后继续按原顺序分流，避免运行中更改模型输出布局。
- 队列满时丢弃采集批次，写入异常记日志。标记筛选控制落盘范围，启用辅助层和数据复制仍有开销。对比开关前后的首 token 延迟、吞吐、显存和丢弃计数，逐模型验收。
- 清空 VLLM_HS_DIR 并按原流程重启即可关闭。需要完全回退时恢复原镜像和原 Chart 配置。


## 4. 故障隔离边界

在线写入连续发生 3 次拷贝、提交或存储错误后，当前 writer 停止接收新批次，成功写入会重置连续失败计数。队列满时仅丢弃当前批次。采集选择或提交入口出现未处理异常时，runner 停用该采集入口。后台线程退出最多等待 1 秒，超时允许丢失剩余数据。排障后由业务方重启实例恢复采集。

同一进程共享模型、显存、CUDA 上下文和通信组。进程被系统终止、设备故障、模型不再提供原生投机解码张量或跨 rank 输出不一致时，Python 异常处理无法保证推理继续。上线前需在隔离实例验证各 rank 输出、压力下的显存余量、采集故障时的推理结果和延迟。
