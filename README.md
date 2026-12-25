# vLLM 在线采集与训练数据管理

没有现成数据集时，可从 XDS 记录真实文本问答的 Token ID，在低峰期回放。已有 JSONL 时，Web 所在机器按选定范围向模型服务发送 HTTP 请求。模型节点运行采集镜像，将分片写入共享存储。Web 端按响应 ID 和 token 数拼接样本，校验后供人工审核。训练侧只接收带 SHA-256 的 JSON 清单。

```mermaid
flowchart LR
    Input["原始 JSONL"] --> Web["Web 服务 · 分段与限速"]
    Web -->|HTTP| Model["模型服务 · vLLM"]
    Model -->|响应 ID 与用量| Web
    Model --> Spool[("共享 spool")]
    Spool --> Merge["Web 端拼接与校验"]
    Web --> Merge
    Merge --> Verified[("verified 样本")]
    Verified --> Review["样本审核"]
    Review --> Manifest["训练数据清单"]
```

## 复用业务方的在线模型

先确认业务方开放了推理和只读指标接口，采集镜像已启用非阻塞写入，并约定了请求标识的透传方式。Web 平台只管理自己的请求和数据，不接管业务服务。

在「服务监测」查看排队、运行请求、KV Cache、GPU、显存以及延迟。负载上升时降低发送速率和并发，达到阈值或监测异常时暂停。已有配置升级后需要补充 `metrics` 才能继续发送。详见[负载保护和采集控制](docs/monitoring.md)。

## 从线上问答到低峰回放

这条路径需要 XDS 适配包和 Web 服务。**初始状态下，问答记录和 Hidden States 采集均关闭。** 单独开启「开始记录」仅保存 Token ID。点击「开始低峰回放」后，Web 后端按负载派发样本，已有 Prefill 引擎对完整问答额外做一次前向。长输入可能分成多个批次。

```mermaid
flowchart TD
    Chat[正常文本请求] --> P[业务 Prefill] --> D[Decode 或混部引擎]
    D --> User[回答用户]
    D -.记录开关开启.-> Q[有界 CPU 队列]
    Q --> Data[(dataset 问答 Token ID)]
    Web[Web 后端] --> Load{模型在线且持续空闲}
    Data --> Web
    Load -->|否| Wait[暂停派发] --> Load
    Load -->|是| Job[共享目录中的单条回放任务]
    Job --> Engine[现有 Prefill 引擎领取并调用 generate]
    Engine --> Filter[按本轮请求 ID 和 Prefill 行选取指定层]
    Filter --> Spool[(spool 分片)]
    Spool --> Check[Web 校验位置、掩码、张量和原始 Token ID]
    Check --> Verified[(verified 训练候选样本)]
```

### 接入和操作

1. 按 [XDS 合入说明](xds/README.md) 安装采集包、管理接口和记录补丁。让 Web 的 `HS_ROOT` 与本实例的 `VLLM_HS_DIR` 指向同一共享目录。每套部署使用独立目录，Web 和引擎使用能互读私有文件的同一服务身份。目录必须支持文件锁、原子重命名和跨机时间同步。
2. 在 [Web 启动配置](#启动-web-前端) 中设置 `HS_SERVICES`，将 `HS_REPLAY_SERVICE` 设为该目录对应的服务名，例如 `export HS_REPLAY_SERVICE=xds1017`。服务绑定由 Web 进程读取，页面上的普通 JSONL 发送节点选择仅用于其他任务。
3. 在「推理采集 → 线上数据与低峰回放」点击「开始记录」，等到「记录中」再发请求。点击「停止记录」，等待队列写完，核对记录条数。只记录完整的单候选文本输出，支持流式增量和非流式累计返回。分离部署跳过 Prefill 占位输出。队列满、请求中断或写入失败可能缺样。
4. 点击「开始低峰回放」。每轮扫描启动时已有的记录，跳过已验证、模型不匹配或超长的样本。仅在所有在线采集端确认回放模式后派发。Web 一次派发一条，任务领取有效期为 5 秒。引擎核对模型、版本目录名和本轮标识，以原始输入 ID 加输出 ID 作为 prompt，使用唯一 cache salt 和 `max_tokens=1`。新增的预测 token 不进入训练样本。
5. 「停止回放」停止派发，等待已派发任务结束。回放完成或失败后自动关闭本轮采集。重新开启时可重试未通过校验的记录。问答记录有独立开关，回放经过单独的引擎调用，不会生成新的问答记录。

一个绑定到现有 XDS 实例的服务配置示例如下。将地址和模型名替换成实际值。

```json
{
  "xds1017": {
    "url": "http://model-host:31035/xds/v1/chat/completions",
    "health": "/xds/v1/models/",
    "model": "DeepSeek-V4.1-Flash-1017",
    "headers": {"model_endpoint": "DeepSeek-V4.1-Flash-1017"},
    "replay_instant_metrics": "/xds/v1/instant_metrics",
    "replay_max_tokens": 4096
  }
}
```

`replay_instant_metrics` 专供回放，要求实例指标覆盖目标模型。Web 每秒检查一次，要求 Decode 并发与 Prefill 负载 token 数连续 5 秒为 0、Decode 引擎在线、指标有效且不超过 10 秒。省略该字段时使用已有的 [metrics 监测](docs/monitoring.md)，要求空闲且运行、等待请求数均为 0。监测失败时暂停。普通 JSONL 发送仍需配置 `metrics`。引擎记录的模型名与对外名称不同时，在服务条目中设置 `replay_model`。每条总输入默认上限为 4096 个 token，还须满足模型上下文上限。

| 控制入口 | 动作 |
|---|---|
| XDS `/xds/v1/dataset` | 沿用管理 Bearer 令牌，使用 `POST /start`、`POST /stop` 和 `GET /status` 控制记录 |
| Web `/api/dataset/start`、`/api/dataset/stop` | 使用 JSON 空对象 POST，控制同一批记录端 |
| Web `/api/replay/start`、`/api/replay/stop`、`/api/replay` | 前两项使用 JSON 空对象 POST，最后一项 GET 查询记录数、本轮验证数和运行状态 |
| XDS `/xds/v1/hidden-states/start` | 仍用于直接采集。直接采集与回放互斥，低峰回放使用 Web 入口 |

### 文件与训练边界

- `dataset/<key>.json` 保存请求 ID、模型、版本目录名、完成时间、结束原因、`prompt_token_ids` 和 `output_token_ids`。Token ID 可还原文本，按原始问答限制访问。训练需要区分 prompt 和回答时，可按同一 key 读取输入长度。
- `replay/` 用于任务领取和确认，`spool/` 存放分片。混合批次只复制本轮回放的 Prefill 行。Web 对齐原始 Token ID，检查位置连续、所有层有效、数值有限且每行非零。
- **训练读取 `verified/replay_<key>.safetensors`**。张量排列为 `[完整问答 token 数, 层数, hidden size]`。按下一 token 训练时使用前 N−1 行预测第 2 至 N 个 token。

回放通过共享目录交给 Prefill 实例，直接进入该引擎的调度队列，前端 HTTP 限流不覆盖这条路径。新业务可能在回放执行期间到达。空闲条件只能降低竞争概率，实际 TTFT、TPOT 与吞吐变化需在相同负载下测量。

## 如何选择 hidden-states 采集方式

**需要保留某次线上推理实际算出的状态时，选当前 XDS 在线采集。已有固定的问答数据集，希望按指定模型版本和层号批量制作训练样本时，适合用独立实例做 Prefill 回放。** 回放时把原请求和已有回答作为输入，只采集输入序列的 hidden states。`max_tokens=1` 限制的是新生成的 token 数，整段输入仍需做 Prefill。

| 比较项 | XDS 在线采集（本项目已实现） | 请求和回答拼接后做 Prefill 回放 |
|---|---|---|
| 数据来源 | 复用真实请求的前向计算，分别从 Prefill 和 Decode 取指定层，再按响应 ID 和 token 位置合并。 | 对固定序列重新计算，可处理历史对话、人工答案，也可换层重跑。得到的是回放时的前向状态。 |
| 对推理性能的影响 | 省去一次完整前向。开启期间，窗口内的普通业务请求也会触发设备到主机的拷贝和后台写盘；高并发时可能影响延迟和吞吐。 | 可批量调度到独立 GPU，隔离线上推理负载，但要承担整段序列的算力与写盘成本。若借用同一在线实例回放，仍会与业务请求竞争资源。 |
| 数据完整性 | 队列满会丢采集批次；前缀缓存命中或请求跨越启停边界也可能缺位置。导出时检查位置连续且唯一、各层掩码完整和数值有效。 | 可关闭前缀复用、检查是否截断，并按样本重试，较容易得到完整序列。只有对话文本时，聊天模板、特殊 token 或重新分词都可能改变输入。 |
| 训练用途 | 适合研究实际生成过程，或提取与某次线上回答对应的教师状态。训练从通过校验的 `verified/` 样本读取。 | 适合在固定语料上批量生成教师状态。若需与在线样本比较，应保留原始 token ID，并对齐权重版本、层号、位置和精度；Prefill 与 Decode 的计算内核也可能带来数值差异。 |

**对齐示例。** 若原请求共 53 个 token，当前在线导出器保留 52 行（位置 0–51），因为最后一个生成 token 通常没有再作为模型输入。把全部 53 个 token 送入 Prefill 回放时，可以得到 53 个输入位置的状态。用于下一 token 预测时，应将位置 0–51 的状态与位置 1–52 的 token 对齐，回放额外生成的那个 token 不属于原回答。[请求导出逻辑](tools/export_request.py) · [样本校验逻辑](tools/assemble.py)

2026-12-25 在 35 节点的 DeepSeek-V4.1-Flash-1017 上验证低峰回放。共记录 5 条合成问答，包含流式和非流式请求，其中 2 条在完整 2P1D 就绪后采集。5 份 BF16 样本的 Token ID 与原始记录逐项一致，形状为 `[N, 4, 5120]`，层号为 `32,36,38,40`。在等待派发期间停止，未生成新分片，重新开启后仅处理未验证的样本。回放期间另发的普通请求未进入采集分片。两种方案尚无同负载性能对照；评估时可同时记录首 token 延迟、输出 token 间延迟、吞吐，以及每 GPU 小时产出的完整样本数。

## 模型侧启动配置

合入 XDS 请先看 [文件清单、补丁和验收步骤](xds/README.md)。

由模型服务方使用对应模型的采集镜像。镜像预声明两个空环境变量，默认关闭采集。XDS Helm 的 card 模式将下面两项追加到 `workerGroups.taskExecutorGroup-card.containerEnv`，Prefill 和 Decode 共用。保留列表中的其他项。

```yaml
- name: VLLM_HS_DIR
  value: "${VLLM_HS_DIR}"
- name: VLLM_HS_LAYERS
  value: "36,37,38,last"
```

Helm 不会自动展开 `${VLLM_HS_DIR}`，合并配置前用实际挂载目录替换占位符。输出目录必须是模型容器内可写且 Web 主机也能访问的共享目录。层号从 1 开始，也可用 `last:4`。修改配置后由业务方重启模型实例。详见 [模型采集配置](docs/capture.md#3-启用采集)。模型启动后默认停止采集。由管理端对本实例调用开启、关闭接口。

### 运行时启停

部署 Kubernetes XDS 时，可直接在推理服务调用 [XDS 启停接口](xds/README.md#kubernetes-xds-管理接口)，无需启动 Web 管理端。

Web 管理端的 `HS_ROOT` 和模型 Pod 的 `VLLM_HS_DIR` 必须指向同一份可读写共享存储，每个独立部署使用独立目录。先更新所有模型 worker 的采集包和 Web 管理端。管理端和 worker 需有权在同一控制目录中创建、读取文件并原子重命名，跨主机使用同步时钟。启动 Web 的命令见下节。

在管理端调用以下接口。先查询 `workers` 是否等于预期的 TP 组数。每个参与采集的 TP 组由 rank 0 注册一个 writer，带数据并行的部署可能在一个 Pod 内注册多个 writer。

```bash
ADMIN=http://127.0.0.1:8765
curl -sS "$ADMIN/api/capture"
curl -sS -X POST -H 'Content-Type: application/json' -d '{}' "$ADMIN/api/capture/start"
curl -sS "$ADMIN/api/capture"
# 完成采集后关闭
curl -sS -X POST -H 'Content-Type: application/json' -d '{}' "$ADMIN/api/capture/stop"
curl -sS "$ADMIN/api/capture"
```

启停接口短暂等待 worker 确认；`200` 表示已确认，`202` 表示命令已发布、仍需轮询。并发下命令被另一次操作取代时返回 `409`。等待 `state=enabled` 再发送需要完整采集的请求。开启期间包含普通业务请求。停止时各 worker 停止接收新批次，已入队分片写完后确认 `disabled`。启停以推理批次为边界，跨越切换边界的请求可能只有部分位置，导出工具会拒绝不完整样本。管理接口沿用控制台的回环地址和 JSON POST 约束，只对受信任的操作者开放。

每个新启动的 writer 初始关闭。滚动更新后出现 `partial` 时，核对实例已就绪，再调用开启接口覆盖当前全部 writer。`unavailable` 表示没有可用的确认结果。状态中的 `confirmed` 和 `workers` 分别表示已确认数和在线数。控制信息保存在共享目录的 `.hs-control/`，worker 在后台读取。控制存储失联时本地许可会过期。关闭期间仍可能存在模型辅助输出层的前向开销。

## 启动 Web 前端

在 **Web 主机** 上操作。一个 Python 进程同时提供静态页面和 API。运行控制台无需安装 Node.js、npm、vLLM 或 CUDA，也无需在模型节点安装前端依赖。

### 1. 安装依赖

以下命令适用于 Linux，使用 Git、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Python 3.11。已有仓库时直接进入仓库根目录，从创建虚拟环境开始。先安装 CPU 版 PyTorch，再安装其余依赖。

```bash
git clone https://github.com/nanxingMy/vllm-online-training.git
cd vllm-online-training
uv venv .venv --python 3.11
uv pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3'
uv pip install -r console/requirements.txt
uv pip check
```

版本范围以 [console/requirements.txt](console/requirements.txt) 为准。

| 运行依赖 | 用途 |
|---|---|
| Flask、Waitress | 提供 Web 页面和 HTTP API |
| NumPy、safetensors | 读取样本、校验张量、计算各层 RMS |
| prometheus-client | 解析模型服务公开的只读指标 |
| tokenizers | 从 Token ID 还原对话文本 |
| PyTorch（CPU 版） | 将共享存储中的分片拼接为请求级样本 |
| SQLite（Python 标准库） | 保存原始输入、任务、审核记录和训练清单 |

### 2. 启动和访问

只想查看页面时，安装完成后即可运行下面的命令。未配置模型服务和共享存储时，页面会提示没有可用服务或存储未连接。

```bash
.venv/bin/python console/app.py
```

在 Web 主机上打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。服务只监听回环地址，没有账号系统。若 Web 主机在远端，在**自己电脑**上另开终端执行端口转发，将 `user@web-host` 换成 Web 主机的登录地址，然后打开同一网址。

```bash
ssh -N -L 8765:127.0.0.1:8765 user@web-host
```

在启动终端按 `Ctrl+C` 停止。端口被占用时可用 `HS_PORT=8766 .venv/bin/python console/app.py`，并同步调整访问地址及转发端口。每个状态目录只运行一个实例，重启会将未完成任务标记为中断。

### 3. 接入模型服务和共享存储

由服务所有者按[模型部署说明](docs/capture.md)开启采集。Web 主机需要能访问模型 HTTP 服务、读取共享目录下的 `spool/` 并写入 `verified/`。在仓库根目录首次配置时，复制[服务示例](examples/services.json)。

```bash
cp examples/services.json services.local.json
```

编辑 `services.local.json`，将 `model-host` 和端口替换为实际模型服务地址，核对 `model`、`headers.model_endpoint` 、`health` 和 `metrics`。示例中的 `/metrics` 需要替换为实际只读指标路径。每个模型服务使用独立条目。本地配置已加入 Git 忽略规则。

停止预览进程后，在同一终端设置环境变量并启动。将示例路径替换为 Web 主机上的实际挂载路径，`HS_ROOT` 指向 `spool/` 和 `verified/` 的父目录。

```bash
export HS_SERVICES="./services.local.json"
export HS_ROOT=./hidden-states
.venv/bin/python console/app.py
```

| 可选变量 | 默认值或用途 |
|---|---|
| `HS_PORT` | HTTP 端口，默认 `8765` |
| `HS_STATE` | 本地可写目录，默认 用户主目录下的 `.local/share/hs-console`。未设置 `HS_ROOT` 时读取该目录下的 `hidden-states/` |
| `HS_MODEL`、`HS_TOKENIZER` | 单模型文本预览使用的模型标识和本地 `tokenizer.json` 路径。未配置时仍可查看张量 |
| `HS_PROFILES` | [多模型解码配置](console/README.md#多模型配置)文件路径，优先于单模型配置 |

环境变量仅在当前终端会话生效。换终端时需重新设置，修改服务配置后需重启。在 Web 主机的另一个终端执行以下命令检查服务。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8765/api/jobs
```

返回 JSON 中的 `nodes` 是模型服务列表。空列表时检查 `HS_SERVICES`，出现 `offline` 时核对服务地址、健康检查路径和模型名。出现 `unknown` 时检查指标路径、字段和时间戳。`idle` 表示按当前采样可发送请求，不能据此判断 GPU 空闲。

### 4. 发起采集

在「推理采集」导入 [JSONL 原始数据](console/README.md#推理采集)，选择服务和起止序号后点击「开始发送」。任务结束后在「样本库」审核已校验样本，通过「数据集」导出[训练清单](console/README.md#训练交接)。

## 目录

| 目录 | 职责 |
|---|---|
| [xds/](xds/README.md) | 模型侧选层、vLLM 接入和异步写盘 |
| [console/backend/sender/](console/backend/sender/) | Web 主机导入输入、发送请求、统计结果并触发拼接 |
| [console/backend/](console/backend/) | 样本校验、文本解码、审核与清单 API |
| [console/static/](console/static/) | 页面、图表、推理采集和审核交互 |
| [tools/](tools/) | 请求级拼接及手工导出 |
| [deploy/](deploy/) | 镜像增量构建、RayCluster dry-run |
| [tests/](tests/) | 单元测试、本地 HTTP 联调、浏览器测试和镜像自测 |
| [docs/](docs/) | 架构、数据格式、历史部署记录及已知限制 |

## 旧命令迁移

从仓库根目录运行 `python3 deploy/build.py`、`python3 deploy/ray.py --help` 和 `python3 tools/export_request.py --help`。Dockerfile 留在根目录。模型启动参数保持不变。导出脚本在 Web 主机运行，测试脚本按需挂载，见[镜像自测](docs/capture.md#6-构建和验证边界)。

## 开发验证

安装控制台依赖后运行 `make check`，需要 uv、Make、Node.js 22.12+ 和 npm。使用 `make format` 统一格式。浏览器联调使用临时数据库、模拟模型服务与合成分片，不调用真实 GPU。

```bash
uv pip install playwright
.venv/bin/playwright install chromium
PYTHONPATH=. .venv/bin/python tests/browser_sender.py
```

[镜像自测](docs/capture.md#6-构建和验证边界)单独运行。CPU 测试不能覆盖真实权重、GPU 并发吞吐及长时间写盘的完整率。
