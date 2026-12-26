# vLLM Hidden States 低峰回放与训练数据管理

**启动低峰回放只需调用 Web 的 `POST /api/replay/start`。** Web 自动通过 HTTP 开启 XDS 的回放采集能力，任务结束时关闭。 模型启动后，问答记录和回放都默认关闭。记录期间只保存原始输入和回答的 Token ID。回放时，已部署的 Prefill 引擎重新计算完整问答，只有本轮标记请求的 Prefill 行会写入采集队列。

已有 XDS 源码仓时，可在本项目根目录执行 `python3 tools/sync_xds.py --target ../XDS`，详见[源码同步脚本](xds/README.md#自动同步到-xds-源码仓)。

首次部署请按 [XDS 接入](xds/README.md) → [回放服务配置](#回放服务配置) → [启动 Web 前端](#启动-web-前端) 操作。已有服务可直接查看[操作步骤](#接入和操作)、[接口与状态](#回放接口与状态)和[压测结果](#完整性与性能验证)。

| 当前准备好的数据 | 在 Web「推理采集」中的操作 |
|---|---|
| 还没有数据集 | 点击「开始记录」，等待业务问答完成，再点击「停止记录」 |
| 已有 JSONL | 先开启记录，再[分段发送](console/README.md#jsonl-分段发送)到绑定的模型实例，发送完成后停止记录 |
| 共享目录已有 `dataset/*.json` | 直接点击「开始低峰回放」，无需再次发送用户请求 |
| 已有 `verified/replay_*.safetensors` | 在「样本库」审核，再到「数据集」导出带 SHA-256 的训练清单 |

> **记录范围与性能。** 问答记录从本实例符合条件的请求中随机采样，可能包含同时段其他业务流量。未设置采样比例时默认全量记录。Token ID 可以还原文本。回放与业务共享 GPU，取消在途回放仍可能影响业务延迟。

## 从线上问答到低峰回放

```mermaid
flowchart TD
    Chat[正常文本请求] --> P[业务 Prefill] --> D[Decode 或混部引擎]
    D --> User[回答用户]
    D -.记录开启且请求被抽中.-> Q[有界 CPU 队列]
    Q --> Data[(dataset 问答 Token ID)]
    UserStart[用户启动 Web 回放] --> Web[Web 后端]
    Web -->|HTTP start| XDS[XDS 开启回放采集]
    XDS -->|HTTP status 确认全部 worker| Dedup
    Web -->|结束或取消后 HTTP stop| Close[XDS 关闭回放采集]
    Data -->|模型、版本和问答 ID| Dedup{当前层组合已有结果或本轮已尝试}
    Dedup -->|是| Skip[跳过重复记录]
    Dedup -->|否| Load{业务连续空闲 5 秒且资源达标}
    Load -->|否| Wait[暂停派发] --> Load
    Load -->|是| Job[共享目录中的单条回放任务]
    Data -->|按样本键读取原始 ID| Engine
    Job --> Engine[现有 Prefill 引擎领取并调用 generate]
    Web -.派发后继续监测并续租.-> Lease{业务到达或保护触发}
    Engine -.本地检测其他请求.-> Lease
    Lease -->|是| Cancel[取消本条回放，保留原记录]
    Cancel --> Load
    Lease -->|否| Filter[按本轮请求 ID 和 Prefill 行选取指定层]
    Filter --> Spool[(spool 分片)]
    Spool --> Check[Web 校验位置、掩码、张量和原始 Token ID]
    Check --> Verified[(verified 训练候选样本)]
```

### 接入和操作

1. 按 [XDS 合入说明](xds/README.md) 安装采集包、管理接口和记录补丁。让 Web 的 `HS_ROOT` 与本实例的 `VLLM_HS_DIR` 指向同一共享目录。每套部署使用独立目录，Web 和引擎使用能互读私有文件的同一服务身份。目录必须支持文件锁、原子重命名和跨机时间同步。
2. 在 [Web 启动配置](#启动-web-前端) 中设置 `HS_SERVICES`，将 `HS_REPLAY_SERVICE` 设为该目录对应的服务名，例如 `export HS_REPLAY_SERVICE=xds1017`。服务绑定由 Web 进程读取，页面上的普通 JSONL 发送节点选择仅用于其他任务。
3. 在「推理采集 → 线上数据与低峰回放」设置[采样比例、条数和时长](#问答记录采样与自动停止)，点击「开始记录」，等到「记录中」再发请求。点击「停止记录」，等待队列写完，核对记录条数。只记录完整的单候选文本输出，支持流式增量和非流式累计返回。分离部署跳过 Prefill 占位输出。队列满、请求中断或写入失败可能缺样。
4. 点击「开始低峰回放」。每轮扫描启动时已有的记录，按[问答内容和采集层去重](#回放去重与换层补采)，跳过模型不匹配的样本。只有配置了 `replay_max_tokens` 才额外按长度筛选，默认不截断问答。仅在所有在线采集端确认回放模式后派发。Web 一次派发一条，任务领取有效期为 5 秒。引擎核对模型、版本目录名和本轮标识，以原始输入 ID 加输出 ID 作为 prompt，使用唯一 cache salt 和 `max_tokens=1`。新增的预测 token 不进入训练样本。
5. 「停止回放」停止派发、撤销未领取任务，并请求取消在途回放。已完成前向且进入校验的样本仍可完成校验。回放完成或失败后自动关闭本轮采集。重新开启时可重试未通过校验的记录。问答记录有独立开关，回放经过单独的引擎调用，不会生成新的问答记录。

### 问答记录采样与自动停止

Web `POST /api/dataset/start` 和 XDS `POST /xds/v1/dataset/start` 控制同一轮记录，选一个入口调用即可。以下请求按 10% 概率抽取问答，最多分配 10,000 条记录名额，最长持续一小时。任一上限先到就停止记录，用户也可以提前停止。记录结束不会自动开始回放。

```bash
ADMIN=http://127.0.0.1:8765
curl -fsS -H 'Content-Type: application/json' \
  -d '{"sample_rate":0.1,"max_samples":10000,"duration_seconds":3600}' \
  "$ADMIN/api/dataset/start"
curl -fsS "$ADMIN/api/dataset/status"
```

| 可选参数 | 取值和默认值 | 作用 |
|---|---|---|
| `sample_rate` | 大于 0 且不超过 1，默认 1 | 每个符合条件的请求只抽样一次，流式回答的所有分片共用该决定。实际比例会波动 |
| `max_samples` | 正整数，默认不限 | 同一共享目录下所有记录 worker 共用本轮上限。重复问答也消耗名额，回放时再去重 |
| `duration_seconds` | 正整数，默认不限 | 从下发开始命令时计时。worker 自行判断到期，关闭 Web 后仍生效 |

- 发送 `{}` 沿用全量记录，无条数和时长上限。模型启动时仍默认关闭。活动期间重复提交同一配置不会重置计数或延长截止时间。更改配置先停止，等 `state=disabled` 后再启动新一轮。
- 查看 `GET /api/dataset/status` 或 `GET /api/replay` 的 `recording`。设置时长时返回 `expires_at`（Unix 秒）。`stop_reason` 的 `manual`、`duration_seconds`、`max_samples` 分别表示手动停止、到期、名额用完。停止时已入队的记录仍可写完。
- 设置条数上限时，后台写入线程在共享锁内先预留名额，再写入问答。推理线程不等待文件锁。`reserved` 是本轮已分配名额，写盘失败或进程退出可能导致实际记录更少。`GET /api/replay` 的 `count` 是历史累计文件数，按 JSON 中的 `dataset_generation` 和状态中的 `generation` 匹配本轮记录。
- 同步升级 Web 和 [XDS 采集模块](xds/README.md#kubernetes-xds-管理接口)。参数非法时 Web 返回 400，XDS 返回 422。记录中变更参数或有旧 worker 无法执行限制时，新的管理端返回 409。

### 回放去重与换层补采

Web 对模型名、版本目录名、`prompt_token_ids`、`output_token_ids` 和实际采集层号求 SHA-256。输入和回答分别参与计算。请求 UUID、时间戳、结束原因不参与。同一实例共享目录内，每个组合每轮最多派发一次。计算摘要和查找历史结果都在 Web 端执行。

- **重复记录和重启**。Web 每轮从 `verified/` 重建索引，命中时核对文件格式、Token ID 和层号。已有结果会跳过，即使新记录的 UUID 不同。原始记录保留，历史重复文件不会自动删除。
- **停止、失败和重试**。校验通过后才原子发布结果。只有分片、取消或缺层时，下一轮可重新派发。删除该组合的全部验证结果后也可以重采。前向完成后、文件发布前异常退出，下一轮可能再次计算。
- **换层**。按 XDS 原流程更新 `VLLM_HS_LAYERS` 并重启。Web 自动读取解析后的层号，例如深度 40 时 `36,37,38,last` 与 `36,37,38,40` 等价。换到不同层组合会重算整条问答，另存新文件。切回原层组合会复用原结果。
- **模型版本**。记录端在线时，Web 根据心跳筛选匹配当前模型和版本的记录。Prefill 领取时仍核对模型和版本。版本取模型目录末级名称。若原地替换权重且名称、版本都不变，请使用新的版本目录或独立的共享目录。
- **升级**。同步更新 Web 和各 worker 的 [hs_capture/control.py](xds/hs_capture/control.py)。采集端通过已有心跳报告层号，记录端报告模型和版本，无需新增环境变量。旧 worker 缺少层号或各 worker 层号不一致时，启动返回 HTTP 409，不下发回放任务。

### 回放服务配置

将以下 JSON 保存为仓库根目录的 `services.local.json`，按部署替换地址和模型名。顶层键 `xds1017` 必须匹配 Web 环境变量 `HS_REPLAY_SERVICE`。该键选择监测服务和 XDS 管理接口地址。Web 从 `url` 取协议、主机、端口，再访问 `/xds/v1/hidden-states/*`。实际领取任务的引擎由共享目录决定，两者必须属于同一实例。

```json
{
  "xds1017": {
    "url": "http://model-host:31035/xds/v1/chat/completions",
    "health": "/xds/v1/models/",
    "model": "DeepSeek-V4.1-Flash-1017",
    "headers": {"model_endpoint": "DeepSeek-V4.1-Flash-1017"},
    "replay_instant_metrics": "/xds/v1/instant_metrics",
    "metrics": {"url": "https://monitor.example.org/xds1017/load"},
    "limits": {"memory_pct": 95, "kv_pct": 75, "ttft_ms": 1000, "tpot_ms": 100}
  }
}
```

**升级时同步更新 Web、XDS 采集包和引擎补丁。** 回放协议 v2 要求所有在线采集 worker 确认支持新协议。旧版 Web 和新版 worker 不应混用。无需改变原始 XDS 启动参数。以上 `metrics` 地址是占位示例，替换成覆盖整个实例的只读[监测服务](docs/monitoring.md)。仅有 `replay_instant_metrics` 时，Web 会拒绝启动回放并返回 HTTP 400。问答记录可单独使用。

### 单机 NVIDIA 实例的本地监测

Web 和所有模型进程位于同一台 NVIDIA 主机，且这些 GPU 全部用于该实例时，可使用仓库的 [本地监测适配器](tools/replay_metrics.py)。Web 端需要能执行 `nvidia-smi`，设置与 Web 相同的 `HS_ROOT` 和 `HS_MODEL`，使用独立进程运行。示例对应两组各 2 个 Prefill DP actor 和一组 4 个 Decode DP actor。

```bash
# 在仓库根目录另开一个终端，使用与 Web 相同的共享目录和服务模型名
export HS_ROOT=./hidden-states
export HS_MODEL=DeepSeek-V4.1-Flash-1017
.venv/bin/python tools/replay_metrics.py --engines 8 --gpus 8 --port 18765
```

将服务条目的 `metrics` 设置为 `{"url":"http://127.0.0.1:18765/load"}`，保留 `replay_instant_metrics`。本地适配器只提供业务并发、等待、KV Cache 和显存四项指标，使用时将示例 `limits` 改为 `{"memory_pct":95,"kv_pct":75}`。需要 TTFT、TPOT 自动保护时接入包含相应延迟的外部监测服务。

回放开启期间各 actor 每 0.5 秒将当前请求计数和最近一次调度统计写入 `.hs-control/*.load`，不写入请求内容。适配器要求本轮快照数量与 `--engines` 一致且更新时间在 3 秒内，读取所有 GPU 的最高显存占用率。关闭回放、快照不齐、显卡数不匹配或读取失败时返回 503。首次启动后等到快照齐全才派发。此适配器只在回放期间提供快照。普通 JSONL 发送需要独立于回放开关、持续可用的监测源。多机场景请使用覆盖全部节点的监测源。

### 业务优先与取消机制

1. Web 每秒采样。监测端提供目标模型的 `model`、Unix 秒 `timestamp`、业务 `running`、`waiting`、各卡最大显存占用百分比 `memory_pct` 和各引擎最大 `kv_pct`。业务计数应排除回放，资源利用率包含回放。无法区分时将所有请求计入，可能导致回放自行取消。业务运行、等待均为 0 且指标连续 5 秒达标才派发一条。缺字段、离线、时间戳超前或超过 10 秒均暂停。
2. 默认显存占用达到 95% 或 KV Cache 达到 75% 时暂停。可在 Web 服务的 `limits` 中按实测余量调整。示例同时要求监测端提供业务 `ttft_ms` 和 `tpot_ms`，达到相应阈值时暂停。未显式配置的延迟指标只有在监测端返回时才按默认阈值检查。这里检查绝对阈值，不会自动推算相对性能下降幅度。
3. 可选的 `replay_instant_metrics` 额外检查 XDS Decode 引擎在线、并发和 Prefill 负载 token 数为 0、数据新鲜且容量有效。它不提供完整的显存保护。已派发期间 Web 继续检查两类指标，业务到达、指标异常或用户停止时撤销回放租约。Web 异常退出后租约最长 3 秒过期。
4. Prefill 领取后检查本地引擎有无其他请求，执行期间约每 100 毫秒复查本地请求和租约。取消仅作用于本条回放的生成任务，由当前 vLLM 的 `AsyncLLM.generate` 处理取消并中止其内部请求。控制文件在后台线程读取。已提交的 GPU 内核可能继续执行，监测、共享存储和调度存在延迟，短请求也可能落在采样间隔内。取消不保证零竞争。
5. 已取消样本保留原记录，不发布到 `verified/`。已写入的分片可能仍在 `spool/`。本轮继续检查下一条，重启回放时可重试。监测持续不正常时等待恢复或手动停止。

引擎记录的模型名与对外名称不同时，在服务条目中设置 `replay_model`。Web 默认按完整的原始问答回放。可选的 `replay_max_tokens` 仅用于跳过超过指定总长度的样本。旧配置中如有此字段，删除后重新加载服务配置即可取消这项筛选。

**生成长度由原请求和模型服务决定。** 记录端读取实际生成的 Token ID，包括以 `length` 结束的回答。回放的 `max_tokens=1` 只控制额外预测的一个 token。完整问答还需预留该 token 的模型上下文空间。

### 回放接口与状态

**回放接口在 Web 管理服务，默认地址为 `http://127.0.0.1:8765`，可通过 `HS_PORT` 修改。** [Web 路由定义](console/backend/sender/replay.py) 中的 `register_replay` 由 [register_jobs](console/backend/sender/__init__.py) 注册。XDS 的 [FastAPI 路由](xds/hs_capture/api.py) 在推理服务端口提供回放采集的开启、状态查询和关闭。XDS 的 OpenAPI 文档只展示该服务自己的路由。

**无需手动先调用 XDS start。** 常规使用只操作 Web。管理端点单独开启时不会执行 Forward，也不会保存普通业务请求的 Hidden States。

```mermaid
sequenceDiagram
    participant U as 用户
    participant W as Web 管理端
    participant X as XDS 前端
    participant P as Prefill 引擎
    U->>W: POST /api/replay/start
    W->>X: GET /xds/v1/hidden-states/status
    X-->>W: replay_only=true
    W->>X: POST /xds/v1/hidden-states/start
    X-->>W: generation 和 expires_at
    W-->>U: 202 已受理
    W->>X: 轮询 status 等待所有 worker 确认
    loop 本轮有待处理数据
        W->>W: 去重，持续空闲 5 秒且资源达标
        W->>P: 经共享目录派发一条回放任务
        P-->>W: 分片和执行结果
        W->>W: 拼接校验并发布完整样本
    end
    W->>X: 完成、停止或异常时 POST /xds/v1/hidden-states/stop
    X-->>W: 排空写入，确认 disabled
```

- [Web 管理客户端](console/backend/sender/xds_capture.py) 先检查 `replay_only=true`，再请求 `{"mode":"replay","managed":true}`。缺少管理令牌、接口不可用或旧版前端不支持时拒绝回放，不会绕过 XDS 写入采集开关。同步升级所有前端副本后再开放回放。
- Web 等待最多 30 秒，确认 `state=enabled`、`confirmed=workers>0`、`missing=0`、实际层号有效、共享目录内的轮次与 HTTP 响应一致。等待期间可随时停止。已确认后仍须满足低峰条件才会派发。
- Web 每 10 秒用本轮 `generation` 调用同一启动接口续期。异常退出或断网时，XDS 的采集授权最迟在最后一次续期后 30 秒到期。单条回放仍使用独立的 3 秒租约。停止和续期均核对轮次，旧轮次不能关闭或重新开启新任务。
- Web 在结束时请求关闭并等待确认。无法确认时请检查 `GET /api/capture`。直接调用 XDS 紧急停止会撤销当前授权。正常使用 `POST /api/replay/stop` 以便撤销派发并清理在途任务。

以下 Web POST 请求都使用 JSON。开始记录时可指定[采样参数](#问答记录采样与自动停止)，其余操作发送 `{}`。两个开关独立，停止回放不会停止问答记录。

| Web 接口 | 操作 | 如何确认 |
|---|---|---|
| `POST /api/dataset/start` | 按可选采样参数开始记录 | 等待 `state=enabled` |
| `GET /api/dataset/status` | 查看本轮记录配置和状态 | 检查 `state`、`reserved`、`expires_at`、`stop_reason` |
| `POST /api/dataset/stop` | 停止记录并排空队列 | `dataset=disabled`，检查 `count` |
| `POST /api/replay/start` | 发起一轮低峰回放 | HTTP 202 表示已受理，查看 `message` 判断是否正在等待空闲 |
| `POST /api/replay/stop` | 停止派发并请求取消在途回放 | 等待 `running=false` 且 `capture=disabled` |
| `GET /api/replay` | 查询两个开关及本轮进度 | `count` 是原始记录总数，`saved` 是本轮新增验证数 |

`running=true` 只表示 Web 调度线程在运行。`capture=enabled` 表示采集端已准备好。两者都不能证明已执行额外前向。查看 `message`、引擎日志及以下计数判断实际进度。

| 计数 | 含义 | 处理建议 |
|---|---|---|
| `deduplicated` | 已有验证结果或本轮已尝试的重复记录数 | 查看 `layers` 确认当前层号，记录总数 `count` 保留重复项 |
| `skipped` | 模型或版本不匹配，或超过可选长度上限 | 核对 `replay_model` 和 `replay_max_tokens` |
| `cancelled` | 本轮取消的回放 | 原记录保留，空闲后重新启动回放 |
| `incomplete` | 目标层缺少有效位置 | 检查模型版本、回放补丁和 `computed_mask`，缺行样本不会发布 |

**管理与排障。** Web 的 `GET /api/capture` 和 `POST /api/capture/stop` 通过 HTTP 转发到 XDS 的状态和紧急停用接口。问答记录仍可通过 `/xds/v1/dataset/{start,stop,status}` 管理。XDS 接口需要 [Bearer 管理令牌](xds/README.md#kubernetes-xds-管理接口)。常规停止应使用 Web 回放接口，以便调度线程完成清理。

以下命令按阶段执行，每次确认状态后再继续。

```bash
ADMIN=http://127.0.0.1:8765
curl -fsS -H 'Content-Type: application/json' -d '{}' "$ADMIN/api/dataset/start"
curl -fsS "$ADMIN/api/replay"
# 等 dataset 为 enabled 后发送正常文本请求，问答完成后再执行下两行
curl -fsS -H 'Content-Type: application/json' -d '{}' "$ADMIN/api/dataset/stop"
curl -fsS "$ADMIN/api/replay"
# 确认 dataset 为 disabled 且 count 已增加
curl -fsS -H 'Content-Type: application/json' -d '{}' "$ADMIN/api/replay/start"
curl -fsS "$ADMIN/api/replay"
# 提前停止时执行
# curl -fsS -H 'Content-Type: application/json' -d '{}' "$ADMIN/api/replay/stop"
```

### 文件与训练边界

- `dataset/<key>.json` 保存记录轮次、请求 ID、模型、版本目录名、完成时间、结束原因、`prompt_token_ids` 和 `output_token_ids`。Token ID 可还原文本，按原始问答限制访问。训练需要区分 prompt 和回答时，可按同一 key 读取输入长度。
- `replay/` 用于任务领取和确认，`spool/` 存放分片。混合批次只复制本轮回放的 Prefill 行。Web 对齐原始 Token ID，检查位置连续、所有层有效、数值有限且每行非零。
- **训练读取 `verified/replay_<key>_<digest>.safetensors`**。`key` 是实际派发的记录 UUID，`digest` 是 64 位十六进制去重摘要。旧的 `verified/replay_<key>.safetensors` 仍可用于训练。Web 依靠对应的原始 JSON 识别旧文件，请保留原始记录且不要原地改写。张量排列为 `[完整问答 token 数, 层数, hidden size]`。按下一 token 训练时使用前 N−1 行预测第 2 至 N 个 token。

DeepSeek-V4.1 的 decoder replay 优化可能只计算部分后层的末尾窗口。引擎补丁在各 TP rank 的模型状态初始化后包装 `add_request`，先调用原方法，只有回放标记 `extra_args.hs_replay` 与内部请求 ID 对应时才对该槽位设置 `_keeps_rows_np=True`。普通请求及槽位复用沿用原方法。保留原生分块 Prefill，不开启 `prompt_logprobs`。该适配依赖当前版本的私有字段，其他模型或不兼容版本沿用原生计算。即使原始 Token ID 完整，也应检查 `computed_mask`。缺行时 Web 保留原始记录、累计 `incomplete` 并继续下一条，只有完整样本才写入 `verified/`。

回放通过共享目录交给 Prefill 实例，直接进入该引擎的调度队列，前端 HTTP 限流不覆盖这条路径。新业务可能在回放执行期间到达。空闲条件只能降低竞争概率，实际 TTFT、TPOT 与吞吐变化需在相同负载下测量。

## 低峰回放与历史方案对比

| 比较项 | 旧版直接采集（已移除） | 同实例低峰回放 |
|---|---|---|
| 计算与拷贝 | 复用原始前向，Prefill 和 Decode 按批次复制指定层输出 | 先记录 Token ID，稍后额外执行完整 Prefill。相同位置和精度下总字节数接近，通常有更少的拷贝调用 |
| 业务影响 | 长输入的拷贝可能增加首 token 延迟，逐步拷贝可能影响输出 token 间隔 | 把额外计算移到空闲时段。新请求仍可能与在途回放竞争 Prefill 资源 |
| 完整性 | 前缀缓存、队列溢出和启停边界可能导致缺行 | 按记录重试，校验每个输入位置。按问答、模型版本和实际层号跳过已验证组合，换层重采保留旧结果 |
| 训练用途 | 保留业务推理当次执行产生的层表示 | 生成完整问答的逐位置训练样本。Prefill 与 Decode 的计算内核可能产生数值差异 |

**对齐示例。** 若原请求共 53 个 token，旧版在线导出器保留 52 行（位置 0–51），因为最后一个生成 token 通常没有再作为模型输入。把全部 53 个 token 送入 Prefill 回放时，可以得到 53 个输入位置的状态。用于下一 token 预测时，应将位置 0–51 的状态与位置 1–52 的 token 对齐，回放额外生成的那个 token 不属于原回答。[请求导出逻辑](tools/export_request.py) · [样本校验逻辑](tools/assemble.py)

## 完整性与性能验证

以下结果来自 2026-12-25 在 35 节点运行的 v2 镜像。该镜像仍有旧版启动入口，测试使用 Web 回放流程。移除直接采集入口后的代码已通过本地测试，尚未在该节点重新部署。

### 训练样本完整性

**补采测试。** DeepSeek-V4.1-Flash-1017，2P1D、8 张 GPU，镜像标签 `hs-replay-1017-20261225-v2`。此前 100 条原始记录中有 78 条已验证。新版重试其余 22 条，首轮成功 21 条，业务探测请求与最长回放重叠时取消 1 条，空闲后重试成功。按原始清单重新读取全部 100 个文件，合计 96,906 个 token。原始 Token ID、位置、层号、掩码、有限值和非零行检查全部通过。最长样本为 BF16 `[47345, 4, 5120]`，层号为 32、36、38、40。此次检查未与独立参考模型逐值对比。

### 开关对照压测

[下载 Excel 报告，含分批数据及逐请求明细](docs/reports/XDS-AB-20261225.xlsx)。压测使用 `host_25_2026-12-13.jsonl` 的前 100 行，与上面的补采清单不同。并发为 8，分 4 批交替先开、先关，统一使用流式返回并保留原始生成长度参数。

| 场景 | 回放开关 | 业务成功数 | TTFT P50 / P95（ms） | TPOT P50 / P95（ms） | 输出吞吐（token/s） |
|---|---|---:|---:|---:|---:|
| 原文件前 100 条 | 关闭 | 95/100 | 938 / 5,479 | 3.35 / 5.23 | 932.5 |
| 原文件前 100 条 | 开启后等待 | 95/100 | 711 / 4,352 | 3.52 / 5.74 | 922.5 |
| 32 条重叠补测 | 关闭 | 32/32 | 357 / 2,052 | 2.99 / 4.67 | 613.3 |
| 32 条重叠补测 | 开启并触发回放 | 32/32 | 916 / 2,223 | 3.23 / 4.85 | 549.4 |

- **等待场景。** 两组均有 5 条请求失败。XDS 的 `prefill_load_token` 持续非零，开启组实际派发 0 次回放。此时吞吐低约 1.1%，无法据此估计额外前向的开销。
- **重叠场景。** 从每批中选取两组均成功的前 8 条。开启组每批先启动一条 47,345 token 的回放，再发送业务请求。引擎日志确认 4 次重叠，4 次回放均取消。开启组 TTFT P95 高约 8.3%，输出吞吐低约 10.4%。
- **解释边界。** TTFT 以客户端收到首个非空内容、推理或工具片段的时间估算。TPOT 按首尾片段间隔除以输出 token 数减一估算，排除单 token 和零间隔。吞吐按总输出 token 数除以各批运行时长之和计算。两组实际生成量不同，前缀缓存未清空，单轮结果无法分离回放、输出长度和缓存的影响。

上线前请用目标业务流量复测延迟、吞吐、显存和取消行为，并与隔离环境的参考结果逐层比对。共享实例无法保证零性能损失。

## 模型侧启动配置

合入 XDS 请先看 [文件清单、补丁和验收步骤](xds/README.md)。

由模型服务方使用对应模型的采集镜像。镜像预声明两个空环境变量，默认关闭采集。XDS Helm 的 card 模式将下面两项追加到 `workerGroups.taskExecutorGroup-card.containerEnv`，Prefill 和 Decode 共用。保留列表中的其他项。

```yaml
- name: VLLM_HS_DIR
  value: "${VLLM_HS_DIR}"
- name: VLLM_HS_LAYERS
  value: "32,36,38,40"
```

Helm 不会自动展开 `${VLLM_HS_DIR}`，合并配置前用实际挂载目录替换占位符。输出目录必须是模型容器内可写且 Web 主机也能访问的共享目录。层号从 1 开始，也可用 `last:4`。修改配置后由业务方重启模型实例。详见 [模型采集配置](docs/capture.md#3-启用采集)。模型启动后默认关闭采集，后续由 Web 调度回放。

### 运行时启停

升级前先通过原入口停止旧任务，等待所有 writer 关闭。同步更新 XDS 前端副本、模型 worker 和 Web，再按[回放接口与状态](#回放接口与状态)操作。新版 XDS 的 `/hidden-states/start` 仅授权回放。Web 不提供 `/api/capture/start`，worker 忽略旧版直接采集命令。

| 现象 | 检查项 |
|---|---|
| 启动回放返回 HTTP 400 | 确认 `HS_REPLAY_SERVICE` 匹配服务名，并配置 `metrics` 和 Web 环境变量 `XDS_HS_CONTROL_TOKEN` |
| 返回 HTTP 502 | 检查 XDS 前端地址、管理令牌、网络及前端服务状态 |
| 返回 HTTP 409 | 检查重复启动、共享目录锁、目录权限和采集 worker 协议版本 |
| 持续等待空闲 | 检查监测时间戳、资源阈值及 XDS 的 `current_parallelism`、`prefill_load_token`，两项都需要归零 |
| `partial` 或 `unavailable` | 查看 `GET /api/capture`，核对共享挂载、worker 心跳、`workers` 和 `confirmed`。每个 TP 组由 rank 0 注册一个 writer |
| 已关闭但模型仍有额外开销 | 关闭会停止新采集并排空已入队写入。模型启动时配置的辅助输出层仍可能增加前向开销 |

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

### 2. 预览和访问

只想查看页面时，安装完成后即可运行下面的命令。未配置模型服务和共享存储时，页面会提示没有可用服务或存储未连接。

```bash
.venv/bin/python console/app.py
```

在 Web 主机上打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。服务只监听回环地址，没有账号系统。若 Web 主机在远端，在**自己电脑**上另开终端执行端口转发，将 `user@web-host` 换成 Web 主机的登录地址，然后打开同一网址。

```bash
ssh -N -L 8765:127.0.0.1:8765 user@web-host
```

在启动终端按 `Ctrl+C` 停止。端口被占用时可用 `HS_PORT=8766 .venv/bin/python console/app.py`，并同步调整访问地址及转发端口。每个状态目录只运行一个实例，重启会将未完成的 JSONL 发送任务标记为中断。回放线程随 Web 进程退出，重启后请检查采集状态，再手动恢复回放。

### 3. 接入模型服务和共享存储

按[回放服务配置](#回放服务配置)创建 `services.local.json`，将实例共享目录挂载到 Web 主机。下面用 `./hidden-states` 表示该挂载点，包含 `.hs-control/`、`dataset/`、`replay/`、`spool/` 和 `verified/`。停止预览进程后从仓库根目录运行。

```bash
export HS_SERVICES="./services.local.json"
export HS_REPLAY_SERVICE=xds1017
# 从与 XDS 前端相同的 Secret 注入，也可在本机安全输入
read -rs -p "XDS 管理令牌 " XDS_HS_CONTROL_TOKEN
export XDS_HS_CONTROL_TOKEN
export HS_ROOT=./hidden-states
.venv/bin/python console/app.py
```

只做记录时，Web 通过共享控制目录启停记录端。需要回放时，Web 要能访问 XDS 管理和负载指标接口。将 [XDS 管理令牌](xds/README.md#kubernetes-xds-管理接口) 注入 Web 进程，勿写入前端页面、推理请求头或配置文件。管理请求使用可信内网或 HTTPS。

| 可选变量 | 默认值或用途 |
|---|---|
| `HS_PORT` | HTTP 端口，默认 `8765` |
| `HS_STATE` | 本地可写目录，默认 用户主目录下的 `.local/share/hs-console`。未设置 `HS_ROOT` 时读取该目录下的 `hidden-states/` |
| `HS_MODEL`、`HS_TOKENIZER` | 单模型文本预览使用的模型标识和本地 `tokenizer.json` 路径。未配置时仍可查看张量 |
| `HS_PROFILES` | [多模型解码配置](console/README.md#多模型配置)文件路径，优先于单模型配置 |

环境变量变更后重启 Web。在另一终端检查绑定服务和记录状态。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8765/api/replay
```

核对 `node`、`dataset` 和 `capture`。未绑定服务时页面禁用回放按钮。状态为 `unavailable` 时先核对共享挂载、访问权限和模型进程心跳。

### 4. 发起采集

- **线上问答**按[记录与回放步骤](#接入和操作)执行。回放进度见 `/api/replay`。
- **已有 JSONL** 时参考 [普通发送配置](examples/services.json)，设置 [metrics](docs/monitoring.md)，在「推理采集」导入 [JSONL 原始数据](console/README.md#推理采集)，选择服务和起止序号后点击「开始发送」。普通发送任务见 `/api/jobs`。

## 目录

| 目录 | 职责 |
|---|---|
| [xds/](xds/README.md) | 问答记录、回放领取、选层、vLLM 接入和异步写盘 |
| [console/backend/sender/](console/backend/sender/) | 低峰回放调度、JSONL 分段发送与样本校验 |
| [console/backend/](console/backend/) | 样本校验、文本解码、审核与清单 API |
| [console/static/](console/static/) | 页面、图表、推理采集和审核交互 |
| [tools/](tools/) | 请求级拼接及手工导出 |
| [deploy/](deploy/) | 镜像增量构建、RayCluster dry-run |
| [tests/](tests/) | 单元测试、本地 HTTP 联调、浏览器测试和镜像自测 |
| [docs/](docs/) | 架构、数据格式、历史部署记录及已知限制 |

## 旧命令迁移

从仓库根目录运行 `python3 deploy/build.py`、`python3 deploy/ray.py --help` 和 `python3 tools/export_request.py --help`。Dockerfile 留在根目录。模型启动参数保持不变。导出脚本在 Web 主机运行，测试脚本按需挂载，见[镜像自测](docs/capture.md#6-构建和验证边界)。

## 开发验证

安装控制台依赖后用 `uv pip install -r tests/requirements.txt` 安装本地 HTTP 联调依赖，再运行 `make check`，需要 uv、Make、Node.js 22.12+ 和 npm。使用 `make format` 统一格式。浏览器联调使用临时数据库、模拟模型服务与合成分片，不调用真实 GPU。

```bash
uv pip install playwright
.venv/bin/playwright install chromium
PYTHONPATH=. .venv/bin/python tests/browser_sender.py
```

[镜像自测](docs/capture.md#6-构建和验证边界)单独运行。CPU 测试不能覆盖真实权重、GPU 并发吞吐及长时间写盘的完整率。
