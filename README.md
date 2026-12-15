# vLLM 在线采集与训练数据管理

Web 所在机器读取原始 JSONL，按选定范围向模型服务发送 HTTP 请求。模型节点运行采集镜像，将分片写入共享存储。Web 端按响应 ID 和 token 数拼接样本，校验后供人工审核。训练侧只接收带 SHA-256 的 JSON 清单。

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

在「服务监测」查看排队、运行请求、KV Cache、GPU、显存以及延迟。负载上升时降低发送速率和并发，达到阈值或监测异常时暂停。已有配置升级后需要补充 `metrics` 才能继续发送。详见[负载保护和按请求采集](docs/monitoring.md)。

## 模型侧启动配置

合入 XDS 请先看 [文件清单、补丁和验收步骤](xds/README.md)。

由模型服务方使用对应模型的采集镜像。镜像预声明两个空环境变量，默认关闭采集。XDS Helm 的 card 模式将下面两项追加到 `workerGroups.taskExecutorGroup-card.containerEnv`，Prefill 和 Decode 共用。保留列表中的其他项。

```yaml
- name: VLLM_HS_DIR
  value: "${VLLM_HS_DIR}"
- name: VLLM_HS_LAYERS
  value: "36,37,38,last"
```

Helm 不会自动展开 `${VLLM_HS_DIR}`，合并配置前用实际挂载目录替换占位符。输出目录必须是模型容器内可写且 Web 主机也能访问的共享目录。层号从 1 开始，也可用 `last:4`。修改配置后由业务方重启模型实例。详见 [Helm 配置与 SFS 挂载](docs/capture.md#3-启用采集)。两个字段仅控制输出和选层，共享业务的按请求筛选仍需按[隔离说明](docs/monitoring.md#按请求标记)启用。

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
| [deploy/](deploy/) | 镜像构建、runner 补丁、RayCluster dry-run |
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
