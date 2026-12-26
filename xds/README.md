# XDS 可选 Hidden States 采集

在 236 集群的 DeepSeek 与 GLM TaskExecutor 容器中，Python 3.12 的包目录同时包含 `xds/` 和 `vllm/`。新增的采集模块作为 `xds.hs_capture` 子包随 XDS 安装。两个镜像的 `opt/xds/script` 存放运维脚本。以下路径分别相对于 Python 包目录和镜像构建上下文。

| 已取样的运行镜像 | Chart 来源 | 核验结果 |
|---|---|---|
| `master_bnt3_deepseek.20261214155315.BNT3.x86_64` | Helm release `xds-cluster` | 3 个运行中的 TE 使用同一镜像摘要，Prefill runner 与补丁要求的源文件摘要相同 |
| `master_bnt3_glm.20261216222345.BNT3.x86_64` | Helm release `xds`，镜像也携带 `opt/deploy_template/xds_template/k8s/xds-cluster` | 13 个运行中的 TE 使用同一镜像摘要，Prefill runner 与 DeepSeek 一致。取样的 GLM Prefill 使用 PP0 和 PP1，当前采集器要求 PP=1，会跳过这类实例 |

## 自动同步到 XDS 源码仓

在本项目根目录或同步工具包的解压目录执行。需要 Python 3.10+（建议与目标 XDS 的 Python 版本一致）和 GNU patch。检查分支时需要 Git。Windows 可在 WSL 中运行。无需启动模型、安装 PyTorch 或连接集群。

```bash
# 假设两个仓库同级，先预览，再写入
python3 tools/sync_xds.py --target ../XDS --dry-run
python3 tools/sync_xds.py --target ../XDS
git -C ../XDS status --short
git -C ../XDS diff
```

[脚本](../tools/sync_xds.py) 递归查找包含 `frontend/frontend_executor.py` 和 `__init__.py` 的 XDS 包，以及包含引擎和补丁包的 `vllm_xds` 目录。首次合入新增 8 个 `hs_capture/*.py` 和 1 个 `hidden_states_patch.py`，将 3 个补丁应用到 5 个既有文件。无需再执行下方手工合入步骤。不会修改 vLLM 原始源码、执行构建、提交或推送。

- 目标是 Git 仓库时，脚本会显示当前分支和提交号，逐文件比较本地 `HEAD`、工作区和本次同步结果。只检查已检出的分支，不执行拉取、切换、暂存或提交。推荐用 `--branch` 校验分支名，不匹配时退出。

  ```bash
  python3 tools/sync_xds.py --target ../XDS --branch feature/hs --dry-run
  python3 tools/sync_xds.py --target ../XDS --branch feature/hs
  ```

- **覆盖范围**。对 9 个采集专用文件按完整内容核对，忽略 CRLF 与 LF 差异。已提交且工作区干净的文件即使是其他实现也会更新到本工具包版本。5 个 XDS 共享文件只处理注册补丁，保留无关代码。遇到无法匹配的注册块会中止。需要改写的已跟踪文件有暂存或未暂存修改时中止。若工作区已同步但分支未提交，脚本会单独提示。
- 多个目录匹配时，用 `--package` 和 `--vllm-xds` 指定相对目标仓根目录的路径。示例中的包位置仅供参考，请以当前分支为准。

  ```bash
  python3 tools/sync_xds.py --target ../XDS --package inference/xds/xds --vllm-xds inference/vllm_xds
  ```

- 默认保留部署配置。需要新增共享目录挂载能力时追加 `--with-chart`，可用 `--chart` 指定相对路径。脚本只更新 Ray 和 FE 两个模板，保留 `values.yaml`、模型层号、存储路径和 Secret。实际配置见下方部署说明。
- 后续更新执行同一命令。脚本逐个检查补丁块。即使同一补丁只合入了部分文件，或一个文件里只合入了部分完整补丁块，脚本也会跳过已匹配的块并补齐缺失的块。若单个代码块只手写了一半或上下文已变化，脚本可能要求手工处理冲突。完整 Git 历史或独立包中的历史清单可用于识别未改动的旧版适配文件。对于无 Git 历史的目录或未跟踪文件，遇到无法识别的自定义适配内容时默认停止，确认已备份并接受替换后才使用 `--overwrite-adapter`。该参数不强制套用不匹配的注册补丁。
- 所有补丁先在临时目录检查，再按文件原子替换。预检失败不写入，写入异常时尝试恢复已改文件。建议从干净的工作分支执行，完成后检查新增文件和差异，再按 XDS 原流程出包。

## 1. 直接合入 XDS 出包

以下路径相对于 **XDS 源码仓库根目录**。采集沿用现有的 `xds_patches = vllm_xds_patch:register_patches` 入口。

| XDS 中的目标 | 合入内容 |
|---|---|
| `vllm_xds/vllm_xds_engine/vllm_xds_engine/hidden_states_patch.py` | 新增 [运行时补丁](vllm_xds/vllm_xds_engine/vllm_xds_engine/hidden_states_patch.py)，保留已安装的原始 vLLM runner |
| `vllm_xds/vllm_xds_patch/vllm_xds_patch/patch/__init__.py` | 将 `XDSHiddenStates` 加入 Ray 默认补丁列表，并在 `manager.apply_from_env` 前注册 |
| `vllm_xds/vllm_xds_patch/vllm_xds_patch/patch_registration.py` | 新增按需导入引擎模块的适配类，spawn worker 在原有模型补丁之后通过 `_apply_patch_safely` 调用它。模型注册子进程沿用原分支 |
| `vllm_xds/vllm_xds_engine/vllm_xds_engine/` 内的 TaskExecutor 和聊天服务 | [记录与回放接入补丁](vllm_xds/vllm_xds_engine/register_dataset.patch) 在 DP actor 完成聊天服务初始化后接入可选模块，并在文本推理生成器处旁路记录结果 |
| 可导入为 `xds.hs_capture` 的子包 | 将 [采集模块](hs_capture/) 放入已有 `xds` Python 包下的 `hs_capture/` |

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
  (cd vllm_xds/vllm_xds_engine && patch --batch --forward --fuzz=0 -p1) < "$ADAPTER/vllm_xds/vllm_xds_engine/register_dataset.patch"
  cp "$ADAPTER/$ENGINE/hidden_states_patch.py" "$ENGINE/"
  mkdir -p "$XDS_PY_PACKAGE/hs_capture"
  cp "$ADAPTER"/hs_capture/*.py "$XDS_PY_PACKAGE/hs_capture/"
  (cd "$XDS_PY_PACKAGE" && patch --batch --forward --fuzz=0 -p1) < "$ADAPTER/frontend/register_capture.patch"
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
    F --> S{本轮回放的 Prefill 行？}
    S -->|否| Skip[不复制到采集队列]
    S -->|是| W[TP rank 0 提交拷贝]
    W --> C[CPU 后台过滤拒绝行并写入 spool]
```

236 上取样的 DeepSeek 和 GLM Prefill、Decode 使用相同的 vLLM worker 插件加载入口。采集插件识别的原始 runner SHA-256 为 `25d555c2d2b7d25bea48bba4696d47f343a228eab29ef2631f231d60128817f2`。从原始业务镜像出包，已包含旧版静态采集补丁的 runner 会触发版本保护。如设置 `VLLM_PLUGINS`，保留已有入口 `xds_patches`。如显式设置 `VLLM_CUSTOM_PATCHES`，在原名单中追加 `XDSHiddenStates`；`VLLM_PATCH_BLACKLIST` 中的同名项可以禁用采集。

从已安装的 wheel 生成镜像增量时，使用对应业务镜像的 Python 包目录，环境中需有 GNU patch。输出含该版本的两个注册文件、引擎模块和采集模块。DeepSeek 和 GLM 应分别生成。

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

旧版静态接入曾在 236 的 DeepSeek 内部请求上生成 7 个分片，导出 BF16 样本形状为 `[51, 4, 5120]`。该数据属于旧版 GPU 验证记录。旧版直接采集按响应 ID 关联 Prefill、Decode 分片。低峰回放只检查本轮 Prefill 分片和完整问答的 Token ID。

## 2. 配置业务实例

[启用示例](deploy_template/xds_template/k8s/xds-cluster/values.enabled.example.yaml) 保留了现场的 keepalive 配置。在 card 模式下，将以下条目合并到 `workerGroups.taskExecutorGroup-card.containerEnv`，保留已有项。Helm 会整体替换列表，不能直接用片段覆盖。检查 Prefill 和 Decode 的 containerEnvOverrides。

```yaml
- name: VLLM_HS_DIR
  value: "${VLLM_HS_DIR}"
- name: VLLM_HS_LAYERS
  value: "36,37,38,last"
```

Helm 不会展开环境变量。先把示例占位符替换为部署方指定的实际目录。目录留空时 runner 不导入采集模块。开启后按 1 起始的辅助层边界采集，last 取模型深度，示例要求深度大于 38。层号留空时深度至少 26 的模型默认采集 8、16、26，较浅模型采集最后一层。修改环境变量后由业务方按原流程重启。

配置目录和层号后，worker 默认关闭采集。Web 通过 HTTP 调用 XDS 前端，由前端发布实例级启停命令，只有低峰回放可以采集，只采本轮标记的 Prefill 行，队列满时跳过当前批次。管理端与 worker 需能读写同一个实例目录下的控制文件。详见[回放接口与状态](../README.md#回放接口与状态)。

如果输出目录已经挂载，可直接使用已有的容器路径。如果需要单独挂载宿主机共享目录，在 XDS 源码根目录应用 [Chart 挂载补丁](deploy_template/xds_template/k8s/xds-cluster/hs-dataset.patch)：

```bash
MOUNT_PATCH="$ADAPTER/deploy_template/xds_template/k8s/xds-cluster/hs-dataset.patch"
git apply --check "$MOUNT_PATCH" && git apply "$MOUNT_PATCH"
```

在部署 values 的 `workerGroups.taskExecutorGroup-card.hsDataset` 下填写 `hostPath` 和 `mountPath`，分别对应宿主机已有的共享目录和容器内的可写目录。`mountPath` 与 `VLLM_HS_DIR` 填同一个值。补丁在 card 模式下给每个 Prefill 和 Decode 追加卷和挂载，保留原有列表。省略 `hsDataset` 即使用原来的挂载。升级旧镜像时先部署新采集代码，再移除旧的请求筛选配置，以免旧 worker 在重启后采集普通请求。

### Kubernetes XDS 管理接口

`/api/replay`、`/api/replay/start` 和 `/api/replay/stop` 由独立的 [Web 管理服务](../console/backend/sender/replay.py) 注册，默认端口为 `8765`。Web 自动调用下列 XDS 接口，回放任务仍通过共享目录派发。相对上一版只需在 XDS 包中更新 [api.py](hs_capture/api.py) 和 [control.py](hs_capture/control.py)，同步更新所有前端和 worker，已有路由注册补丁不变。

| XDS 接口 | 职责 |
|---|---|
| `POST /xds/v1/hidden-states/start` | 只允许 `mode=replay`，收到 `202` 后查询状态。单独开启不会调度任何推理 |
| `GET /xds/v1/hidden-states/status` | 返回 `replay_only`、`generation`、层号和 worker 确认情况，Web 管理的会话还有 `expires_at` |
| `POST /xds/v1/hidden-states/stop` | Web 提交当前 `generation` 关闭本轮，过期轮次返回 409。管理员可用空请求紧急关闭 |

Web 调用启动接口时传 `{"mode":"replay","managed":true}`，随后每 10 秒携带本轮 `generation` 续期。失联 30 秒后 worker 自动停用。旧 worker 不支持自动到期时，XDS 拒绝 Web 管理的回放。直接手工调用 `start` 传 `{}` 仅用于接口验证，不设定时限，验证结束请手动关闭。

升级[回放去重](../README.md#回放去重与换层补采)时同步更新 Web 和各 worker 的 [control.py](hs_capture/control.py)。后台心跳增加采集层号和记录端的模型、版本。无需修改推理代码、路由和启动参数。

35 的 `pipeline-east4-d2` 中，`ray-svc` 将请求转发给 `frontend-executor` Pod。以 Pod 内安装的 Python 包目录为起点，启停接口的调用路径如下。

| Pod 内的相对路径 | 职责 |
|---|---|
| `xds/frontend/frontend_executor.py` | 在注册 `models_router` 后导入 `xds.hs_capture.api.router`，以已有的 `_FE_ROUTE_PREFIX`（`/xds/v1`）注册路由。 |
| `xds/hs_capture/api.py` | 定义 `/hidden-states` 和 `/dataset` 两组启停及状态接口，校验管理令牌。 |
| `xds/hs_capture/control.py` | 前端通过 `capture_status` 发布命令、汇总确认。Prefill 和 Decode Pod 内的 `WorkerControl` 读取命令并回报状态。 |
| `xds/hs_capture/writer.py` | 写入器根据本地开关决定是否接收新批次，停止时排空已接收的写入。 |

问答记录使用同一管理令牌和独立的 `/xds/v1/dataset/{start,stop,status}`。请在共享目录下预建 `.hs-control/dataset/` 和其中的 `lock`，沿用父控制目录及其锁文件的用户组与读写权限。FrontendExecutor 只需挂载原有控制目录。引擎与 Web 需能读写共享根下的 `dataset/`、`replay/`、`spool/` 和 `verified/`。详见 [低峰回放设计和操作](../README.md#从线上问答到低峰回放)。

启用[问答采样与自动停止](../README.md#问答记录采样与自动停止)时，同步更新 Web、所有 FrontendExecutor 和 worker。XDS 侧本次仅更新 [api.py](hs_capture/api.py)、[control.py](hs_capture/control.py) 和 [dataset.py](hs_capture/dataset.py)，不添加启动参数。旧版前端可能忽略请求体，升级后请先核对状态中的采样参数。记录端必须有权限在 `.hs-control/dataset/` 内加锁和原子替换控制文件。

独立的 XDS FrontendExecutor 提供以下接口，与推理共用服务地址。每个实例使用独立的数据目录。所有前端副本与 GPU worker 必须访问同一个 `.hs-control` 目录，底层文件系统需要支持共享文件锁和原子重命名，节点时钟需要同步。

1. 将 [路由注册补丁](frontend/register_capture.patch) 和采集包一起出包。使用 `prepare_package.py` 时会自动接入镜像中已有的 `frontend_executor.py`。仅含推理 worker 的旧镜像可继续构建采集包。
2. 在 XDS 源码根目录应用 [前端挂载补丁](deploy_template/xds_template/k8s/xds-cluster/hs-frontend.patch)。将 `feTemplate.hsDataset.hostPath` 和 `mountPath` 设为该实例 worker 的宿主共享目录和容器目录。预先在共享目录下创建 `.hs-control`，仅允许前端及 worker 的服务用户或共享组访问和写入目录；共享的 `lock` 文件需允许两者打开写入。前端只挂载此控制子目录。
3. 在部署的命名空间生成管理令牌，并将下方条目合并到原有 `feTemplate.containerEnv`。将同一个 Secret 作为 `XDS_HS_CONTROL_TOKEN` 注入 Web 后端。令牌仅提供给前端和有权启停采集的调用方。

```bash
kubectl -n "$NS" create secret generic xds-hs-control --from-file=token=<(openssl rand -hex 32 | tr -d '\n')
```

```yaml
- name: XDS_HS_CONTROL_TOKEN
  valueFrom:
    secretKeyRef:
      name: xds-hs-control
      key: token
```

```bash
TOKEN=$(kubectl -n "$NS" get secret xds-hs-control -o jsonpath='{.data.token}' | base64 -d)
# 示例按 10% 采样，最多 10000 条或一小时
DATASET="$XDS_URL/xds/v1/dataset"
curl -fsS -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"sample_rate":0.1,"max_samples":10000,"duration_seconds":3600}' "$DATASET/start"
curl -fsS -H "Authorization: Bearer $TOKEN" "$DATASET/status"
# 可提前结束问答记录
# curl -fsS -X POST -H "Authorization: Bearer $TOKEN" "$DATASET/stop"

API="$XDS_URL/xds/v1/hidden-states"
curl -sS -H "Authorization: Bearer $TOKEN" "$API/status"
# 日常使用仅调用 Web。下列命令仅供独立验证新版 XDS，先确认 status 返回 replay_only=true
# curl -fsS -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{}' "$API/start"
# curl -fsS -H "Authorization: Bearer $TOKEN" "$API/status"
# 验证完成或需要紧急停止时调用
# curl -fsS -X POST -H "Authorization: Bearer $TOKEN" "$API/stop"
```

新 worker 默认关闭，只接受低峰回放命令。启动回放和正常停止使用 [Web 回放接口](../README.md#回放接口与状态)。XDS 的紧急停止会撤销采集许可，可能导致当前 Web 任务因控制命令变更而结束。收到 `202` 后轮询 `status`，直至 `state=disabled` 且 `confirmed == workers`，并检查 Web 的 `running=false`。问答记录独立控制。

## 3. 验收与回退

- 目前支持生成模型、PP=PCP=DCP=1、关闭快速 KV 共享且模型提供原生辅助层接口。每个 TP 组仅 rank 0 写入 `VLLM_HS_DIR/spool/`。Web 和训练程序独立部署。
- 先在测试实例检查原投机解码层的顺序和输出。采集初始化失败时尝试恢复原层配置。执行阶段先保留投机解码所需的张量，再选择采集层。停用采集后继续按原顺序分流，避免运行中更改模型输出布局。
- 队列满时丢弃采集批次，写入异常记日志。运行时开关控制落盘时间段，启用辅助层和数据复制仍有开销。对比开关前后的首 token 延迟、吞吐、显存和丢弃计数，逐模型验收。
- 清空 VLLM_HS_DIR 并按原流程重启即可关闭。需要完全回退时恢复原镜像和原 Chart 配置。


## 4. 故障隔离边界

在线写入连续发生 3 次拷贝、提交或存储错误后，当前 writer 停止接收新批次，成功写入会重置连续失败计数。队列满时仅丢弃当前批次。采集选择或提交入口出现未处理异常时，runner 停用该采集入口。后台线程退出最多等待 1 秒，超时允许丢失剩余数据。排障后由业务方重启实例恢复采集。

同一进程共享模型、显存、CUDA 上下文和通信组。进程被系统终止、设备故障、模型不再提供原生投机解码张量或跨 rank 输出不一致时，Python 异常处理无法保证推理继续。上线前需在隔离实例验证各 rank 输出、压力下的显存余量、采集故障时的推理结果和延迟。
