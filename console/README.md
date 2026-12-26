# Hidden States 样本管理

安装依赖、启动命令、端口转发及服务检查见[仓库首页的启动 Web 前端](../README.md#启动-web-前端)。本页介绍样本管理、文本解码和接口使用。

- 样本库只读访问 HS_ROOT/verified 中的 xds-hs-assembled-1 文件。刷新时校验位置、维度、有效掩码、非零向量和有限值。BF16、F16 和 F32 均按实际精度读取。首轮读取需要扫描所有文件，面向小批量样本管理。
- 文本从 token_ids 解码。单模型模式显式设置 HS_MODEL，沿用 DeepSeek 对话模板，显示最后一轮输入和可见回答。没有匹配的分词器时只展示张量信息。RMS 是每个位置每层隐藏向量的均方根。小图只取最后一层的前 256 个位置，详情页可逐位置检查。
- 点击一条样本，填写备注，选择已通过并保存。勾选通过的同模型、同规格样本创建数据集。排除样本不会删除 SFS 文件。审核和清单写入 HS_STATE/console.db，默认目录 用户主目录下的 .local/share/hs-console。当前仅单机使用，没有账号系统。
- 数据集清单保存当时选定的样本引用，不冻结 SFS 实体文件。后续审核变更不改写已有版本。训练侧需挂载同一 SFS 并核对 SHA-256，文件缺失或变化时不要使用。

## 多模型配置

未设置 `HS_ROOT` 时从 `$HS_STATE/hidden-states` 读取。多模型场景将 `HS_PROFILES` 设为本地 JSON 文件路径并重启服务。配置优先于单模型的 `HS_MODEL` 和 `HS_TOKENIZER`。按样本中的完整模型标识优先匹配，再尝试展示名。不同来源的同名模型请使用完整标识。以下是格式示例，标记需按对应模型实际模板填写。

```json
{
  "models/example/v1": {
    "tokenizer": "models/example/v1/tokenizer.json",
    "user": "<user>",
    "assistant": "<assistant>",
    "end": "<end>"
  },
  "another-model": {
    "tokenizer": "models/another/tokenizer.json",
    "user": "[Q]",
    "assistant": "[A]",
    "end": "[END]",
    "think_start": "[THINK]",
    "think_end": "[/THINK]"
  }
}
```

解码器按分隔符截取最后一轮，默认识别 `<think>` 与 `</think>`。复杂模板需扩展 `backend/decoders.py` 并验证预览。张量校验独立于解码。清单按完整模型标识、架构、层号、隐藏维度和精度检查兼容性。若同一模型路径被原地更新，路径无法区分权重版本，建议使用不可变的模型目录。

## 训练交接

进入数据集页面，下载 JSON 给同事，或在服务所在机器读取以下接口。远程训练程序不能直接使用本机回环地址。无需指定训练框架，也不会触发训练任务。

| 接口 | 返回 |
|---|---|
| GET /api/datasets | 已创建的清单列表 |
| GET /api/datasets/{id}/manifest | 指定版本的 hs-manifest-1 JSON 文件 |

每份清单包含 id、name、created、schema 和 samples。每条样本包含 id、path、sha256、model、model_source、architecture、shape、layers、dtype 和 size。新清单的 `path_base` 为 `HS_ROOT`，样本路径相对于训练侧挂载目录。模型标识中的本地目录以摘要代替，同名模型按来源区分。历史清单保持原内容。训练侧读取示例如下。

```python
import hashlib
import json
import os
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
for item in manifest["samples"]:
    path = Path(os.environ["HS_ROOT"]) / item["path"]
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
            raise ValueError(f"样本已变化 {path}")
    print(path, item["layers"], item["shape"])
```


## 推理采集

### 线上数据与低峰回放

在「推理采集」上方填写采样比例、最多记录条数和时长（秒），点击「开始记录」。默认比例为 1，条数和时长留空表示不限。达到任一上限后会自动停止，也可提前点击「停止记录」。待记录端关闭并显示条数后点击「开始低峰回放」。页面显示绑定服务、进度、本轮验证数和去重数。Web 使用 `HS_REPLAY_SERVICE` 绑定的 XDS 地址和监测服务。回放前将 XDS 前端的管理令牌作为 `XDS_HS_CONTROL_TOKEN` 注入 Web 后端。用户只需点击一次「开始低峰回放」，Web 自动通过 HTTP 启用 XDS、核对所有 worker、按低峰条件派发并在结束时关闭。Prefill 通过共享目录领取任务。详见[配置及操作](../README.md#从线上问答到低峰回放)。

| Web 接口 | 功能 |
|---|---|
| POST /api/dataset/start | 可传 `{"sample_rate":0.1,"max_samples":10000,"duration_seconds":3600}`，详见[采样与自动停止](../README.md#问答记录采样与自动停止) |
| GET /api/dataset/status | 查询本轮采样参数、已分配名额、截止时间和停止原因 |
| POST /api/dataset/stop | 发送 `{}` 提前停止问答记录 |
| POST /api/replay/start、POST /api/replay/stop | 使用 JSON 空对象，启动低峰回放或停止派发 |
| GET /api/replay | 查看记录端、采集端、实际层号 `layers`、本轮验证数 `saved` 和去重数 `deduplicated` |

上述路由由 Web 后端的 [register_replay](backend/sender/replay.py) 注册，默认端口为 `8765`。回放样本保留完整问答的 N 个输入位置。审核时选择 `verified/replay_<key>_<digest>.safetensors`，旧文件也可继续使用。详见[回放去重与换层补采](../README.md#回放去重与换层补采)。原始记录位于 `dataset/<key>.json`。页面「数据集」中的训练清单单独管理已审核样本。

### JSONL 分段发送

「开始发送」使用单独的原始输入库。文件采用 UTF-8 JSONL，上传请求上限 64 MiB。空行跳过，每条记录支持纯文本 prompt 或 system、user、assistant 的多轮文本 messages。下例为两条请求。

```jsonl
{"prompt":"给出三个素数。"}
{"messages":[{"role":"user","content":"介绍一下长江。"}]}
```

选择服务和从 1 开始的非空行序号，两端均包含。并发数 1–32，每秒请求上限 0–100，0 表示不限速。暂停或停止只影响后续发送，在途请求仍会完成。停止后继续处理已收到的响应。原始输入和任务结果保存在本地 SQLite，默认不自动清理。

服务列表来自 [配置示例](../examples/services.json)。每个入口的 url 是完整聊天接口地址，health 是同一主机的模型列表路径。支持 XDS 列表以及 OpenAI 兼容的 data 数组。模型在线且指标允许发送时，未被本控制台占用的入口才可选择。详细策略见[负载保护](../docs/monitoring.md)。普通兼容服务可以省略 headers，使用 `/v1/models` 和 `/v1/chat/completions`。如需 Bearer 鉴权，用 token_env 指定环境变量名。无活动任务时，可在「服务监测」中点击「重新加载服务配置」。

单进程部署。Web 服务直接发送非流式 HTTP POST，不执行 SSH 命令。重启后未结束的任务标记为中断，不自动重发。不同入口可同时分配不同分段，允许重叠。每个入口一次只接受一个任务。

普通发送只发起推理请求。需要训练样本时，先开启问答记录，发送完成后停止记录，再执行[低峰回放](../README.md#回放接口与状态)。回放结果请查看 `GET /api/replay` 和 `verified/`。发送任务按响应 ID 统计的采集数仅适用于旧版分片。

| 接口 | 功能 |
|---|---|
| GET /api/capture | 查询本实例在线 writer 数和确认状态 |
| POST /api/capture/stop | 紧急停用采集，正常停止请调用 `POST /api/replay/stop` |
| POST /api/services/reload | 重新读取 Web 主机的 HS_SERVICES 文件 |
| POST /api/inputs | multipart 字段 file 导入 JSONL |
| GET /api/inputs | 原始输入列表 |
| POST /api/jobs | 使用 node、dataset、first、last、parallel 和 rate 创建任务，可选 title 和 max_tokens |
| GET /api/jobs | 模型服务和最近 100 条任务 |
| POST /api/jobs/{id}/{action} | JSON 空对象，action 为 pause、resume 或 stop |
| GET /api/jobs/{id}/results | 按输入序号返回响应 ID、总 token 数与采集标志 |
