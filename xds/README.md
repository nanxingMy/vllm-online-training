# XDS 可选 Hidden States 采集

在 236 集群的 DeepSeek 与 GLM TaskExecutor 容器中，Python 3.12 的包目录同时包含 `xds/` 和 `vllm/`。新增的采集模块作为 `xds.hs_capture` 子包随 XDS 安装。两个镜像的 `opt/xds/script` 存放运维脚本。以下路径分别相对于 Python 包目录和镜像构建上下文。

| 已取样的运行镜像 | Chart 来源 | 核验结果 |
|---|---|---|
| `master_bnt3_deepseek.20261214155315.BNT3.x86_64` | Helm release `xds-cluster` | 3 个运行中的 TE 使用同一镜像摘要，Prefill runner 与补丁要求的源文件摘要相同 |
| `master_bnt3_glm.20261216222345.BNT3.x86_64` | Helm release `xds`，镜像也携带 `opt/deploy_template/xds_template/k8s/xds-cluster` | 13 个运行中的 TE 使用同一镜像摘要，Prefill runner 与 DeepSeek 一致。取样的 GLM Prefill 使用 PP0 和 PP1，当前采集器要求 PP=1，会跳过这类实例 |

## 1. 直接合入 XDS 出包

以下路径相对于 **XDS 源码仓库根目录**。采集沿用现有的 `xds_patches = vllm_xds_patch:register_patches` 入口。

| XDS 中的目标 | 合入内容 |
|---|---|
| `vllm_xds/vllm_xds_engine/vllm_xds_engine/hidden_states_patch.py` | 新增 [运行时补丁](vllm_xds/vllm_xds_engine/vllm_xds_engine/hidden_states_patch.py)，保留已安装的原始 vLLM runner |
| `vllm_xds/vllm_xds_patch/vllm_xds_patch/patch/__init__.py` | 将 `XDSHiddenStates` 加入 Ray 默认补丁列表，并在 `manager.apply_from_env` 前注册 |
| `vllm_xds/vllm_xds_patch/vllm_xds_patch/patch_registration.py` | 新增按需导入引擎模块的适配类，spawn worker 在原有模型补丁之后通过 `_apply_patch_safely` 调用它。模型注册子进程沿用原分支 |
| 可导入为 `xds.hs_capture` 的子包 | 将 [四个采集模块](hs_capture/) 放入已有 `xds` Python 包下的 `hs_capture/` |

[注册补丁](vllm_xds/vllm_xds_patch/register_hidden_states.patch) 包含表中两个现有文件的改动。先在 XDS 源码根目录执行以下命令。示例假定两个仓库并列检出，将 `XDS_PY_PACKAGE` 设为当前分支中生成 `import xds` 的包目录（包含 `__init__.py`）。

```bash
ADAPTER=../vllm-online-training/xds
REGISTRATION="$ADAPTER/vllm_xds/vllm_xds_patch/register_hidden_states.patch"
ENGINE=vllm_xds/vllm_xds_engine/vllm_xds_engine

(
  set -eu
  test -f "${XDS_PY_PACKAGE:?请设置 XDS Python 包目录}/__init__.py"
  test -f "$ENGINE/__init__.py"
  git apply --check "$REGISTRATION"
  git apply "$REGISTRATION"
  cp "$ADAPTER/$ENGINE/hidden_states_patch.py" "$ENGINE/"
  mkdir -p "$XDS_PY_PACKAGE/hs_capture"
  cp "$ADAPTER"/hs_capture/*.py "$XDS_PY_PACKAGE/hs_capture/"
)
```

按 XDS 原流程重建并安装 `vllm_xds_patch`、`vllm_xds_engine` 和包含 `xds.hs_capture` 的包。若分支曾合入旧的独立入口 `xds_hidden_states`，移除该项后重新出包，确保补丁白名单和黑名单只经现有注册器生效。

```mermaid
flowchart LR
    XDS[XDS TaskExecutor] --> P[Prefill worker]
    XDS --> D[Decode worker]
    P --> E[xds_patches]
    D --> E
    E --> R[Ray PatchManager 或 spawn 注册器]
    R --> G{VLLM_HS_DIR 已设置}
    G -->|是| H[校验 runner 并在内存中接入采集]
    G -->|否| N[原推理流程]
    H --> L[load_model 配置原生辅助层]
    L --> F[execute_model 分流投机解码和采集层]
    F --> S[sample_tokens 剔除拒绝 token]
    S --> W[TP rank 0 异步写入 spool]
```

236 上取样的 DeepSeek 和 GLM Prefill、Decode 使用相同的 vLLM worker 插件加载入口。采集插件识别的原始 runner SHA-256 为 `25d555c2d2b7d25bea48bba4696d47f343a228eab29ef2631f231d60128817f2`。从原始业务镜像出包，已包含旧版静态采集补丁的 runner 会触发版本保护。如设置 `VLLM_PLUGINS`，保留已有入口 `xds_patches`。如显式设置 `VLLM_CUSTOM_PATCHES`，在原名单中追加 `XDSHiddenStates`；`VLLM_PATCH_BLACKLIST` 中的同名项可以禁用采集。

从已安装的 wheel 生成镜像增量时，使用对应业务镜像的 Python 包目录，环境中需有 GNU patch。输出含该版本的两个注册文件、引擎模块和四个采集模块。DeepSeek 和 GLM 应分别生成。

```bash
python3 xds/prepare_package.py "$PACKAGE_ROOT" xds-registry-overlay
```

在新镜像的独立进程中检查插件能否启用。检查只加载 Python 类，不加载模型权重。

```bash
VLLM_HS_DIR=. python3 -B - <<'PYTHON'
from vllm.plugins import load_general_plugins
load_general_plugins()
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
assert GPUModelRunner.__dict__.get("_xds_hs_patch_installed")
PYTHON
```

236 的 DeepSeek Prefill 和 GLM Decode 容器已在独立进程中验证此注册补丁的 Ray、spawn 路径，覆盖关闭、名单过滤、原生选层和 CPU 样本导出。DeepSeek 自测使用留存的原始 runner。

旧版静态接入曾在 236 的 DeepSeek 内部请求上生成 7 个分片，导出 BF16 样本形状为 `[51, 4, 5120]`。该数据属于旧版 GPU 验证记录。新镜像端到端验收需分别检查 Prefill、Decode 分片和最终样本。现场普通 HTTP 入口会重新生成请求 ID，开启按标记采集时需选择能透传该 ID 的入口。

## 2. 配置业务实例

[启用示例](deploy_template/xds_template/k8s/xds-cluster/values.enabled.example.yaml) 保留了现场的 keepalive 配置。在 card 模式下，将以下条目合并到 `workerGroups.taskExecutorGroup-card.containerEnv`，保留已有项。Helm 会整体替换列表，不能直接用片段覆盖。检查 Prefill 和 Decode 的 containerEnvOverrides。

```yaml
- name: VLLM_HS_DIR
  value: "${VLLM_HS_DIR}"
- name: VLLM_HS_LAYERS
  value: "36,37,38,last"
```

Helm 不会展开环境变量。先把示例占位符替换为部署方指定的实际目录。目录留空时 runner 不导入采集模块。开启后按 1 起始的辅助层边界采集，last 取模型深度，示例要求深度大于 38。层号留空时深度至少 26 的模型默认采集 8、16、26，较浅模型采集最后一层。修改环境变量后由业务方按原流程重启。

采集器始终只保存标记请求，队列满时跳过当前采集批次。网关必须把采集请求的 ID 传到 worker，形如 `hs_` 后接 32 位小写十六进制字符。先验证普通请求无落盘、标记请求有落盘。请求 ID 只能用于筛选，网关还需限制谁能设置标记。

如果输出目录已经挂载，可直接使用已有的容器路径。如果需要单独挂载宿主机共享目录，在 XDS 源码根目录应用 [Chart 挂载补丁](deploy_template/xds_template/k8s/xds-cluster/hs-dataset.patch)：

```bash
MOUNT_PATCH="$ADAPTER/deploy_template/xds_template/k8s/xds-cluster/hs-dataset.patch"
git apply --check "$MOUNT_PATCH" && git apply "$MOUNT_PATCH"
```

在部署 values 的 `workerGroups.taskExecutorGroup-card.hsDataset` 下填写 `hostPath` 和 `mountPath`，分别对应宿主机已有的共享目录和容器内的可写目录。`mountPath` 与 `VLLM_HS_DIR` 填同一个值。补丁在 card 模式下给每个 Prefill 和 Decode 追加卷和挂载，保留原有列表。省略 `hsDataset` 即使用原来的挂载。升级旧镜像时先部署新采集代码，再移除旧的请求筛选配置，以免旧 worker 在重启后采集普通请求。

## 3. 验收与回退

- 目前支持生成模型、PP=PCP=DCP=1、关闭快速 KV 共享且模型提供原生辅助层接口。每个 TP 组仅 rank 0 写入 `VLLM_HS_DIR/spool/`。Web 和训练程序独立部署。
- 先在测试实例检查原投机解码层的顺序和输出。采集初始化失败时尝试恢复原层配置。执行阶段先保留投机解码所需的张量，再选择采集层。停用采集后继续按原顺序分流，避免运行中更改模型输出布局。
- 队列满时丢弃采集批次，写入异常记日志。标记筛选控制落盘范围，启用辅助层和数据复制仍有开销。对比开关前后的首 token 延迟、吞吐、显存和丢弃计数，逐模型验收。
- 清空 VLLM_HS_DIR 并按原流程重启即可关闭。需要完全回退时恢复原镜像和原 Chart 配置。


## 4. 故障隔离边界

在线写入连续发生 3 次拷贝、提交或存储错误后，当前 writer 停止接收新批次，成功写入会重置连续失败计数。队列满时仅丢弃当前批次。采集选择或提交入口出现未处理异常时，runner 停用该采集入口。后台线程退出最多等待 1 秒，超时允许丢失剩余数据。排障后由业务方重启实例恢复采集。

同一进程共享模型、显存、CUDA 上下文和通信组。进程被系统终止、设备故障、模型不再提供原生投机解码张量或跨 rank 输出不一致时，Python 异常处理无法保证推理继续。上线前需在隔离实例验证各 rank 输出、压力下的显存余量、采集故障时的推理结果和延迟。
