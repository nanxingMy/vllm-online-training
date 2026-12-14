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

## 快速开始

1. 按[镜像构建和模型部署说明](docs/capture.md)开启采集。Web 主机和模型节点需要挂载同一份共享存储。
2. 按[控制台配置](console/README.md)在 Web 主机安装依赖，复制 [services.json](examples/services.json) 并修改模型服务地址。模型节点无需部署请求发送脚本。
3. 在「推理采集」中导入 JSONL，选择模型服务和起止序号，确认发送。任务完成后在「样本库」审核样本，通过「数据集」导出训练清单。

## 目录

| 目录 | 职责 |
|---|---|
| [hs_capture/](hs_capture/) | 模型侧选层、vLLM 接入和异步写盘 |
| [console/backend/sender/](console/backend/sender/) | Web 主机导入输入、发送请求、统计结果并触发拼接 |
| [console/backend/](console/backend/) | 样本校验、文本解码、审核与清单 API |
| [console/static/](console/static/) | 页面、图表、推理采集和审核交互 |
| [tools/](tools/) | 请求级拼接及手工导出 |
| [deploy/](deploy/) | 镜像构建、runner 补丁、RayCluster dry-run |
| [tests/](tests/) | 单元测试、本地 HTTP 联调、浏览器测试和镜像自测 |
| [docs/](docs/) | 架构、数据格式、历史部署记录及已知限制 |

## 旧命令迁移

从仓库根目录运行 `python3 deploy/build.py`、`python3 deploy/ray.py --help` 和 `python3 tools/export_request.py --help`。Dockerfile 留在根目录。镜像内的脚本路径和模型启动参数保持不变。

## 开发验证

安装控制台依赖后运行 `make check`，需要 uv、Make、Node.js 22.12+ 和 npm。使用 `make format` 统一格式。浏览器联调使用临时数据库、模拟模型服务与合成分片，不调用真实 GPU。

```bash
uv pip install playwright
.venv/bin/playwright install chromium
PYTHONPATH=. .venv/bin/python tests/browser_sender.py
```

[镜像自测](docs/capture.md#6-构建和验证边界)单独运行。CPU 测试不能覆盖真实权重、GPU 并发吞吐及长时间写盘的完整率。
