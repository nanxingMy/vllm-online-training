# Hidden States 样本管理

在仓库根目录启动，使用 Python 3.11 或更高版本。界面绑定 127.0.0.1，默认端口 8765。在远程工作区中可将该端口转发到本地浏览器。

```bash
uv venv .venv
uv pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3'
uv pip install -r console/requirements.txt
cp examples/services.json services.local.json
# 编辑 services.local.json，填入真实地址与模型名
export HS_SERVICES=$PWD/services.local.json
export HS_ROOT=/path/to/hidden-states
export HS_MODEL=DeepSeek-V4.1-Flash-1017
export HS_TOKENIZER=/path/to/DeepSeek-V4.1-Flash-1017/v1/tokenizer.json
.venv/bin/python console/app.py
```

- 样本库只读访问 HS_ROOT/verified 中的 xds-hs-assembled-1 文件。刷新时校验位置、维度、有效掩码、非零向量和有限值。BF16、F16 和 F32 均按实际精度读取。首轮读取需要扫描所有文件，面向小批量样本管理。
- 文本从 token_ids 解码。单模型模式显式设置 HS_MODEL，沿用 DeepSeek 对话模板，显示最后一轮输入和可见回答。没有匹配的分词器时只展示张量信息。RMS 是每个位置每层隐藏向量的均方根。小图只取最后一层的前 256 个位置，详情页可逐位置检查。
- 点击一条样本，填写备注，选择已通过并保存。勾选通过的同模型、同规格样本创建数据集。排除样本不会删除 SFS 文件。审核和清单写入 HS_STATE/console.db，默认目录 ~/.local/share/hs-console。当前仅单机使用，没有账号系统。
- 数据集清单保存当时选定的样本引用，不冻结 SFS 实体文件。后续审核变更不改写已有版本。训练侧需挂载同一 SFS 并核对 SHA-256，文件缺失或变化时不要使用。

## 多模型配置

未设置 `HS_ROOT` 时从 `$HS_STATE/hidden-states` 读取。多模型场景将 `HS_PROFILES` 设为本地 JSON 文件路径并重启服务。配置优先于单模型的 `HS_MODEL` 和 `HS_TOKENIZER`。按样本中的完整模型标识优先匹配，再尝试展示名。不同来源的同名模型请使用完整标识。以下是格式示例，标记需按对应模型实际模板填写。

```json
{
  "/models/example/v1": {
    "tokenizer": "/models/example/v1/tokenizer.json",
    "user": "<user>",
    "assistant": "<assistant>",
    "end": "<end>"
  },
  "another-model": {
    "tokenizer": "/models/another/tokenizer.json",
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

每份清单包含 id、name、created、schema 和 samples。每条样本包含 id、path、sha256、model、model_source、architecture、shape、layers、dtype 和 size。训练侧读取示例：

```python
import hashlib
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
for item in manifest["samples"]:
    path = Path(item["path"])
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
            raise ValueError(f"样本已变化 {path}")
    print(path, item["layers"], item["shape"])
```


## 推理采集

「推理采集」使用单独的原始输入库。文件采用 UTF-8 JSONL，上传请求上限 64 MiB。空行跳过，每条记录支持纯文本 prompt 或 system、user、assistant 的多轮文本 messages。下例为两条请求。

```jsonl
{"prompt":"给出三个素数。"}
{"messages":[{"role":"user","content":"介绍一下长江。"}]}
```

选择服务和从 1 开始的非空行序号，两端均包含。并发数 1–32，每秒请求上限 0–100，0 表示不限速。暂停或停止只影响后续发送，在途请求仍会完成。停止后继续处理已收到的响应。原始输入和任务结果保存在本地 SQLite，默认不自动清理。

服务列表来自 [配置示例](../examples/services.json)。每个入口的 url 是完整聊天接口地址，health 是同一主机的模型列表路径。支持 XDS 列表以及 OpenAI 兼容的 data 数组。服务可发送表示模型在线且本控制台没有占用该入口，无法判断 GPU 是否空闲。普通兼容服务可以省略 headers，使用 `/v1/models` 和 `/v1/chat/completions`。如需 Bearer 鉴权，用 token_env 指定环境变量名。更改配置后重启控制台。

单进程部署。Web 服务直接发送非流式 HTTP POST，不执行 SSH 命令。重启后未结束的任务标记为中断，不自动重发。不同入口可同时分配不同分段，允许重叠。每个入口一次只接受一个任务。

任务发送结束后，Web 主机扫描 `HS_ROOT/spool`，按 XDS 响应 ID 与 `usage.total_tokens - 1` 进行拼接。未完成时等待两秒再扫描一次。通过校验的文件写入 `HS_ROOT/verified`，已有同名文件跳过并计入未采集。任务报告分别统计推理成功、请求失败、采集成功与缺失。晚到分片可凭请求明细中的 rid 和 total 重新[手工导出](../docs/capture.md)。训练数据集只能由审核通过的样本生成。

| 接口 | 功能 |
|---|---|
| POST /api/inputs | multipart 字段 file 导入 JSONL |
| GET /api/inputs | 原始输入列表 |
| POST /api/jobs | 使用 node、dataset、first、last、parallel 和 rate 创建任务 |
| GET /api/jobs | 模型服务和最近 100 条任务 |
| POST /api/jobs/{id}/{action} | JSON 空对象，action 为 pause、resume 或 stop |
| GET /api/jobs/{id}/results | 按输入序号返回响应 ID、总 token 数与采集标志 |
