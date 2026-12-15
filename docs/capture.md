# vLLM Hidden States 采集方案与实现

> **版本说明**　35 节点历史部署的旧版在队列满时会丢批，历史测试中 10 次请求只有 4 条通过完整性校验。在线采集优先保障推理，队列满时丢弃采集批次。尚未替换线上镜像或重新测量 GPU 吞吐。镜像增量包由 `deploy/build.py` 生成。

本项目在 XDS 的 vLLM 0.34.0 镜像中接入模型原生 `aux_hidden_states`。调用方沿用原来的聊天接口。Prefill 和 Decode 各自在推理过程中写出按批次划分的 safetensors 文件。需要完整请求样本时，使用响应中的 `id` 和 `usage.total_tokens` 单独导出。

## 模块边界与开发检查

- `hs_capture/config.py` 解析选层和队列配置，`hs_capture/writer.py` 负责有界缓冲、异步写盘及计数。两者均无需导入 vLLM。
- `xds_hs.py` 和 `patch.py` 适配当前镜像的 GPUModelRunner。新模型需支持原生辅助层输出，并验证层号含义、张量布局和分片方式。更换 runner 版本需重新核对补丁和源码摘要。
- `assemble.py` 负责请求拼接和校验，`export_request.py` 封装 XDS ID 与总长度规则。控制台只读取通过校验的请求文件。
- `console/backend/` 提供文件校验、解码和清单 API。`console/static/` 将 API、图表、界面组件和页面交互分开。训练侧只消费 `hs-manifest-1`。

使用 Python 3.11+、uv、Node.js 22.12+、npm 和 Make。在仓库根目录执行以下命令。镜像内的 Torch 与 vLLM 测试单独运行，见第 6 节。

```bash
uv venv .venv --python 3.11
uv pip install -r console/requirements.txt
make check
# 修改代码后可用 make format 统一格式
```

`make check` 运行 Ruff、ESLint、Prettier 和 Python、JavaScript 测试。提交前应为新增选层规则、模型解码模板和数据格式补充测试。环境专属路径、模型标识和工作组名通过配置注入。下文保留 35 节点作为部署实例。

## 1. 部署架构

下文为 2026-12-14 的历史实例，实际地址和服务状态请以当前集群为准。该部署使用 DeepSeek-V4.1-Flash-1017。Kubernetes 命名空间为 `pipeline-east4-d2`，RayCluster 为 `xds-cluster-kuberay`。四个工作组各运行一个 TP=2 的实例，共 8 张 GPU。单次请求通常经过一个 Prefill 和一个 Decode 实例。

```mermaid
flowchart TB
    Client["Web 服务端 · 原始 JSONL 分段发送"] -->|"HTTP · 192.168.31.35:31015"| Svc["ray-svc · 8115 → 8000"]
    Svc --> FE["XDS Frontend"]
    FE --> JE["Job Executor · 请求调度"]
    subgraph Node["35 节点 · KubeRay · 8 GPU"]
        direction LR
        P["Prefill × 2<br/>每实例 TP=2 · 共 4 GPU"]
        D["Decode × 2<br/>每实例 TP=2 · 共 4 GPU"]
        P -->|"KV Cache 传输"| D
    end
    JE -->|"分配预填充任务"| P
    JE -->|"分配生成任务"| D
    D -->|"生成结果"| JE
    JE -->|"响应"| FE
    FE -->|"id 与 usage"| Client
    P -.->|"各实例 TP rank 0"| SFS[("SFS · spool/")]
    D -.->|"各实例 TP rank 0"| SFS
    SFS --> Export["Web 自动拼接或手工导出"]
    Client -.->|"响应 ID 和总 token 数"| Export
    Export --> Sample[("verified/ · 单请求样本")]
```

实线展示请求、KV 传输和导出路径，虚线展示异步写盘和导出所需的响应信息。**收到 HTTP 响应时，后台线程可能还在写最后几个分片。**

| Ray 工作组 | XDS 资源 | TE_SERVER_PORT | Ray Dashboard Agent |
|---|---|---:|---:|
| taskExecutorGroup2prefill1 | prefill-1 | 31700 | 33300 |
| taskExecutorGroup2prefill2 | prefill-2 | 31701 | 33301 |
| taskExecutorGroup2decode1 | decode-1 | 31702 | 33302 |
| taskExecutorGroup2decode2 | decode-2 | 31703 | 33303 |

四个 Pod 使用 hostNetwork，同一节点的端口不能冲突。图中只展示主要数据通路，Ray Head、控制组和 Task Executor Manager 负责资源及执行器管理。

## 2. 采集框架与代码入口

```mermaid
flowchart TD
    Load["GPUModelRunner.load_model"] --> Conf{"configure<br/>设置了 VLLM_HS_DIR？"}
    Conf -->|"否"| Off["原推理流程"]
    Conf -->|"是"| Layers["Capture.__init__<br/>合并采集层与原有辅助层"]
    Layers --> Forward["execute_model<br/>模型返回主输出和原生 aux"]
    Forward --> Split["Capture.draft / select · 按层号分流"]
    Split -->|"原有辅助层 37 / 38 / 39"| Draft["dSpark 投机解码"]
    Split -->|"采集层 36 / 37 / 38 / 40"| Pending["TP rank 0 暂存本步张量"]
    Forward -->|"主输出"| Sample["sample_tokens · 采样与拒绝判定"]
    Sample -->|"num_rejected"| Submit["Capture.submit"]
    Pending --> Submit
    Submit --> Capacity{"队列和字节预算充足？"}
    Capacity -->|"队列满或单批超限"| Drop["丢弃本批 · dropped 加一"]
    Capacity -->|"是"| Copy["异步复制到 pinned CPU 内存<br/>记录 CUDA Event"]
    Copy --> Queue["有界队列"]
    Queue --> Writer["BatchWriter.write · 后台等待事件"]
    Writer --> Save["BatchWriter.save<br/>剔除拒绝尾部 · 构造有效性掩码"]
    Save --> Disk[("临时文件原子改名到 spool/")]
```

以本次 DeepSeek 配置为例，模型一次返回第 36、37、38、39、40 层辅助状态。第 37、38 层同时供采集和 dSpark 使用，第 39 层只送回 dSpark。输出采用模型原生的层边界表示，最后一层采集的是模型提供的辅助状态，不能直接当作最终归一化后的 logits 输入。

| 文件 | 职责与阅读顺序 |
|---|---|
| [deploy/build.py](../deploy/build.py) / [Dockerfile](../Dockerfile) | 在原镜像上增加 Python 文件和补丁，继承启动命令。已验证 containerd 增量构建路径 |
| [patch.py](../deploy/patch.py) | 校验原始 runner 的 SHA256，在 load_model、execute_model、sample_tokens 三处插入调用 |
| [xds_hs.py](../xds/hs_capture/xds_hs.py) | configure 开关、Capture 选层与分流、调用 BatchWriter |
| [assemble.py](../tools/assemble.py) | Web 主机上的严格拼接工具。按完整 worker ID 拼接，遇到额外位置也会拒绝 |
| [export_request.py](../tools/export_request.py) | 与 assemble.py 配套使用。按 XDS 响应 ID 匹配两侧分片，裁掉超出用量的尾部，校验并导出 |
| [test_capture.py](../tests/image/test_capture.py) | 模拟层选取、TP 去重、拒绝 token、多请求拆分、重放掩码、缺失与重复位置测试 |
| [ray.py](../deploy/ray.py) | 仅对零副本 Ray 工作组生成部署与回滚补丁，执行服务端 dry-run。运行 python3 deploy/ray.py --help 查看参数 |

构建时由容器内 Python 解释器定位 vLLM 所在的包目录。关键路径相对于该目录如下。

- `hs_capture/xds_hs.py` 为采集模块，`vllm/v1/worker/gpu/model_runner.py` 为打补丁后的执行入口。
- `vllm/models/deepseek_v41/nvidia/model.py` 和 `vllm/models/glm5next/common/model.py` 提供模型原生辅助输出。
- 运行镜像只新增 `hs_capture/{__init__,config,writer,xds_hs}.py`。构建补丁、导出工具和测试脚本不随运行镜像分发。Dockerfile 使用 BuildKit 只读挂载构建脚本。

## 3. 启用采集

### XDS Helm 启动配置

核对的基础镜像为 `master_bnt3_deepseek.20261207180827.BNT3.x86_64`，原始入口为 `vllm serve`，用户为 `service`。Dockerfile 和 containerd 两种构建路径都在采集镜像中声明空值 `VLLM_HS_DIR` 和 `VLLM_HS_LAYERS`。输出目录为空时关闭采集，层号为空时沿用默认选层。镜像不包含具体模型的输出路径。

XDS `xds-cluster` Chart 1.0.20 使用 `global.enableTaskExecutorGroups=true` 和 `global.taskExecutorGroupType=card` 时，实际启动由 RayCluster 的 worker 模板控制。将 [示例 values](../xds/xds-cluster/values.enabled.example.yaml) 中的两项 `VLLM_HS_*` 合并到原有 `workerGroups.taskExecutorGroup-card.containerEnv`。不要放入所有角色共享的 `common.containerEnv`。检查各 `taskExecutorGroups[].containerEnvOverrides` 没有覆盖这两个值。保留现有镜像地址配置方式，由业务方选择相应的采集镜像。

**Helm 会整体替换数组。** 先将 `${VLLM_HS_DIR}` 替换为实际目录，Helm 不负责展开变量。示例保留了此次核对的 keepalive 设置。其他部署若有更多条目，应先将它们一并保留，不可直接覆盖原列表。Web 的 `HS_ROOT` 指向同一存储，模型的 `VLLM_HS_DIR` 必须是容器内路径。

如果容器已挂载对应 SFS 路径，只改上述两项。现场模板仅挂载了模型权重盘，缺少该 SFS 挂载。在每个工作节点已挂载 SFS 并预建目录、服务用户有写权限的前提下，可在 **Chart 副本** 上使用[可选挂载补丁](../xds/xds-cluster/templates/raycluster-cluster.yaml.patch)。补丁只适用于上述版本的默认 TE 挂载分支，使用 `VLLM_HS_DIR` 生成同路径 hostPath 和 volumeMount，仅允许补丁中规定的共享存储根目录下的规范子目录。已有自定义挂载时请使用原存储方案。

```bash
# 在仓库根目录执行，替换为业务方的 Chart 副本和已合并的 values 路径
CHART=./xds-cluster-copy
VALUES=./merged-values.yaml
# 仅在缺少 SFS 挂载时执行以下两行
patch --dry-run -F0 -d "$CHART" -p1 < xds/xds-cluster/templates/raycluster-cluster.yaml.patch
patch -F0 -d "$CHART" -p1 < xds/xds-cluster/templates/raycluster-cluster.yaml.patch
# 应用挂载补丁后离线渲染，不提交集群
helm template xds-cluster "$CHART" -f "$VALUES" --show-only templates/raycluster-cluster.yaml
```

### 已渲染的 Pod 模板示例

在已有工作组的 Pod 模板中合并以下字段。保留原容器参数、环境变量和挂载。示例中的变量由部署方在提交前替换，容器与宿主机使用相同目录。其他节点需要预先挂载同一存储并准备可写目录。

```yaml
# spec.workerGroupSpecs[*].template.spec 中的相关字段
volumes:
  - name: hs-sfs
    hostPath:
      path: ${VLLM_HS_DIR}
      type: Directory
containers:
  - name: ray-worker
    image: localhost/xds:hs-f475385533  # 重新构建后以 IMAGE 文件为准
    imagePullPolicy: IfNotPresent
    volumeMounts:
      - name: hs-sfs
        mountPath: ${VLLM_HS_DIR}
    env:
      - name: VLLM_HS_DIR
        value: ${VLLM_HS_DIR}
      - name: VLLM_HS_LAYERS
        value: "36,37,38,last"
      - name: VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS
        value: "trtllm_batch_decode_mla,fp4_gemm,mxfp8_gemm,flashinfer::trtllm_fp4_block_scale_moe,trtllm_fp4_block_scale_moe"
```

- **开关**　不设置或清空 `VLLM_HS_DIR` 即关闭采集。由部署环境传入容器内可写目录的完整路径即可开启。各实例和 TP rank 的层配置应一致。
- **层号**　从 1 开始计数。省略时深度至少 26 的模型沿用 `8,16,26`，更浅的模型取最后一层。`3` 只选第 3 层，`last:3` 选最后 3 层。可用 `36,37,38,last` 自动解析最后一层。升序输出，重复或越界会报错。
- **启动调优**　首次部署因 FlashInfer 调优耗时触发约 35 分钟的 XDS 初始化超时。这里列出 35 节点实际使用的跳过列表。它独立于采集开关，可能影响吞吐，尚未做性能对比。
- **部署范围**　配置片段只描述已有 RayCluster 的 worker 模板。复制到新集群还需完成 XDS 资源登记、工作组副本设置和端口分配。当前本地镜像未推送到 SWR。

在线采集优先保留推理结果。采集失败或队列已满时，分片可能不完整。连续 3 次写入或拷贝失败后停用当前写入器，退出时最多等待后台写入 1 秒。只将通过完整性校验的样本交给训练。详见[故障隔离边界](../xds/README.md#4-故障隔离边界)。

## 4. 文件与张量

```text
${VLLM_HS_DIR}/
├── spool/<worker UUID>/<12 位 step>.safetensors   在线写入，每步一份，可含多个请求
├── verified/<response_id>.safetensors             按请求导出后生成
└── warmup/<worker UUID>/...                       本次部署手工归档的预热文件
```

每次初始化采集器都会创建新 UUID。一个目录不能永久对应某张 GPU 或某个工作组。重启后新的预热请求可能出现在 spool 中，当前实现不会自动归档。不要按文件先后顺序直接拼接不同 worker 的数据。

原始格式为 `xds-hs-1`。B 表示请求数，T 表示本批保留的 token 行数，L 表示层数，H 表示隐藏维度。

| 字段 | 形状或类型 | 用途 |
|---|---|---|
| metadata.request_ids | JSON 字符串数组 | 与本批请求顺序对应的 worker ID |
| offsets | [B+1] | 第 i 个请求占用半开区间 offsets[i] 到 offsets[i+1] |
| prefill_lengths | [B] | 当前 worker 记录的预填充长度 |
| token_ids / positions | 各 [T] | 输入 token ID 和请求内绝对位置 |
| hidden_states | [T,L,H] | 模型原始精度，本次为 BF16 |
| layer_ids | [L] | 张量第二维对应的实际层号 |
| computed_mask | [T,L] | 滑窗重放未计算的层标记为 false |

本次每行隐藏张量占用 4 × 5120 × 2 = 40 KiB。每个写入进程通过 `VLLM_HS_MAX_BATCHES` 和 `VLLM_HS_MAX_BYTES` 控制在途批数和隐藏张量字节预算，默认 16 和 2147483648。在线配置默认使用 `drop`，即使显式指定 `VLLM_HS_OVERFLOW=block` 也会告警并按 `drop` 处理。队列满或单批超过字节预算时直接跳过该批采集。检查 `saved`、`dropped`、`errors` 以及逐请求校验结果。原始分片无自动清理，需关注容量及小文件数量。

## 5. 从一次推理导出样本

在能访问 35 节点的终端发起请求，记录响应的 `id` 和 `usage.total_tokens`。请求头 `model_endpoint` 必填。

```bash
curl --noproxy '*' -sS http://192.168.31.35:31015/xds/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'model_endpoint: DeepSeek-V4.1-Flash-1017' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"只回复 OK"}],"max_tokens":64,"stream":false}'
```

以下示例使用首次验证时的参数。该请求的原始分片已清理，完整样本仍可直接读取。重新导出时请在 35 节点将 `RID` 和 `TOTAL` 替换为新请求的响应 ID 和总 token 数。脚本读取整个 spool，重复导出同一 ID 会原子替换同名文件。

```bash
# 在挂载同一存储且已安装 torch、safetensors 的源码目录执行
HS_DIR="${HS_ROOT:?}"
RID=c2fe5e6952ba44e9bc8b57e0f232ba7e
TOTAL=53
python3 tools/export_request.py "$HS_DIR" "$RID" "$TOTAL"
```

### 实测对齐过程

示例请求返回 `OK`，输入 41 个 token，生成 12 个 token，无前缀缓存命中。Prefill 和 Decode 的内部 ID 分别以 `-9bee5d9a` 和 `-9b110aa5` 结尾。导出脚本匹配响应 ID 本身或以响应 ID 加连字符开头的 worker ID。

```mermaid
flowchart LR
    P["Prefill · 1 个分片<br/>位置 0–39"] --> Join["按请求切片<br/>合并两侧数据"]
    D["Decode · 6 个分片<br/>位置 40–53"] --> Join
    Join --> Cut["保留位置小于 52 的行<br/>原始分片不变"]
    Cut --> Check{"位置连续且唯一<br/>掩码完整、数值有效？"}
    Check -->|"通过"| File["verified · BF16<br/>52 × 4 × 5120"]
    Check -->|"失败"| Stop["报错并停止本次导出"]
```

此导出模式假设最后一个生成 token 不再作为下一步输入，目标行数为 `usage.total_tokens - 1`。本例保留 0–51，裁掉 52、53 两个额外位置。采样器报告的拒绝尾部已在写盘前过滤，异步执行仍可能留下额外行。缓存命中的前缀不会补算。若位置缺失、重复、掩码不全或出现非有限值及全零向量，导出会失败。先等待写盘结束，再检查缓存命中和丢批日志。导出不验证文本重新分词的一致性。

在含 PyTorch 和 safetensors 的环境中读取样本。

```python
from safetensors.torch import load_file
from pathlib import Path

import os

root = Path(os.environ["HS_ROOT"])
data = load_file(root / "verified/c2fe5e6952ba44e9bc8b57e0f232ba7e.safetensors")
print(data["hidden_states"].shape, data["hidden_states"].dtype)
print(data["layer_ids"].tolist(), data["computed_mask"].all().item())
# torch.Size([52, 4, 5120]) torch.bfloat16
# [36, 37, 38, 40] True
```

## 6. 构建和验证边界

基础镜像为 `swr.cn-southwest-2.myhuaweicloud.com/dataartsfabric/xds:master_bnt3_deepseek.20261207180827.BNT3.x86_64`。35 节点历史部署镜像为 `localhost/xds:hs-1214-fefa9bbc57`，manifest 为 `sha256:6c9659c417a76f363f99a66a270fd24d46beaa167b12091ef07d7c630a312610`。

历史重构的镜像为 `localhost/xds:hs-f475385533`，已在 35 节点通过 CPU 自测，尚未上线。

在已缓存相同基础镜像全部层的节点，从工程目录运行。前两种安装方式任选其一。`hs-delta.tar` 只含增量，不能直接作为完整 Docker 镜像加载。

```bash
# 方式一：导入现有增量包
ctr -n k8s.io images import hs-delta.tar

# 方式二：按源码构建并导入，实际标签见生成的 IMAGE 文件
python3 deploy/build.py

# 对新构建版本做 CPU 自测，容器内采用与宿主机相同的挂载位置
HS_TEST_DIR=$(realpath tests/image)
HS_TOOL_DIR=$(realpath tools)
ctr -n k8s.io run --rm \
  --mount "type=bind,src=$HS_TEST_DIR,dst=$HS_TEST_DIR,options=rbind:ro" \
  --mount "type=bind,src=$HS_TOOL_DIR,dst=$HS_TOOL_DIR,options=rbind:ro" \
  "$(cat IMAGE)" hs-test env PYTHONPATH="$HS_TOOL_DIR" python3 "$HS_TEST_DIR/test_capture.py"
ctr -n k8s.io images export xds-hs-full.tar "$(cat IMAGE)"
```

| 范围 | 已验证程度 |
|---|---|
| DeepSeek-V4.1-Flash-1017 | 35 节点 2P2D、TP=2、dSpark，真实推理和单请求样本已验证 |
| GLM-5.3 / Glm5Next | 已测原生选层逻辑与模拟层，尚未做真实权重端到端验证 |
| 执行条件 | GPUModelRunner 生成模式，PP、PCP、DCP 均为 1，关闭 kv_sharing_fast_prefill |
| 尚未验证 | Dockerfile 独立构建、CUDA Graph 全路径、长期高并发下的吞吐与丢批率 |

参考 [DeepSeek-V2-Lite-Chat 的采集方案与实现](https://github.com/xingwupu-oss/vllm-hidden-states-pd/blob/5ba4c603fa883c917a89abcea890a0f7d01acac0/docs/vllm_hidden_states%E6%96%B9%E6%A1%88%E4%B8%8E%E5%AE%9E%E7%8E%B0_20261125.md)。本项目使用 XDS 请求 ID 和独立的分片格式，读取时请使用本目录提供的工具。
