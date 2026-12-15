# 共享服务的只读监测与采集保护

## 上线前检查

1. 服务方确认可以发送的请求范围，提供模型接口、只读指标地址和共享目录。与业务方一起设定阈值。下述数值仅供初始联调使用，不代表实际性能承诺。
2. Web 主机安装 `console/requirements.txt` 中的依赖。将 [services.json](../examples/services.json) 复制到本机，修改地址、模型和指标映射，设置 `HS_SERVICES`。不在配置中明文保存访问令牌，使用 `token_env` 指定环境变量名。
3. 在「服务监测」重新加载服务配置。活动任务结束后才能重载。未提供监测时仍能查看历史样本、审核、导出训练清单，但禁止新发送。
4. 先在隔离环境测试带标记和普通请求混合的批次，确认只有目标请求落盘。确认业务延迟和排队指标处于约定范围后再逐步增加负载。

## 指标接入

每个服务单独配置 `metrics`。可以使用同一主机上以斜杠开头的 HTTP 路由或独立对象，例如 `{"url":"https://monitor.example.org/load","token_env":"MONITOR_TOKEN"}`。独立对象不继承推理服务的认证信息。读取方式均为 HTTP GET。

- `metrics_format` 为 `prometheus_text` 时，直接读取实时暴露的指标。默认识别 `vllm:num_requests_running`、`vllm:num_requests_waiting`、`vllm:kv_cache_usage_perc` 或 `vllm:gpu_cache_usage_perc`（0–1 比例），以及 `DCGM_FI_DEV_GPU_UTIL`。各指标对匹配的序列取最大值。若无采样时间，则以读取时间为准。只用于专属实时端点，不应对接可能返回历史数据的缓存。
- 可通过 `gauges` 指定自定义即时指标名称，如 `{"ttft_ms":"business_ttft_p95_ms","tpot_ms":"business_tpot_p95_ms","memory_pct":"business_memory_percent"}`。自定义值使用下表单位。直方图需要监测端先聚合。
- `metrics_format` 为 `json`（默认）时支持下方格式，也支持 Prometheus 即时查询返回的 vector。查询 URL 需包含编码后的查询参数，每条序列的 `model` 标签对应目标模型，`field` 标签对应下表字段，每个字段限一条序列。查询端应排除过期底层样本，查询时间可能晚于实际采集时间。多节点或 PD 分离时应由监测端覆盖所有相关实例，不要只取一台机器。
- JSON 中的 `timestamp` 是 Unix 秒，示例时间需替换为当前采样时间。缺失、超前或超过 10 秒的样本不能授权发送。指标必须是有限非负数，百分比取 0–100。

```json
{
  "model": "DeepSeek-V4.1-Flash-1017",
  "timestamp": 1797300000,
  "running": 2, "waiting": 0, "kv_pct": 20,
  "gpu_pct": 31, "memory_pct": 70,
  "ttft_ms": 180, "tpot_ms": 15
}
```

## 业务保护

| 字段 | 默认暂停阈值 |
|---|---|
| running / waiting | 8 条运行中 / 1 条等待 |
| kv_pct | KV Cache 75% |
| gpu_pct / memory_pct | GPU 利用率 85% / 显存占用 95% |
| ttft_ms / tpot_ms | 首 Token 1000 ms / 每 Token 100 ms |

`running`、`waiting`、`kv_pct` 必填。其他指标有值就参与决策，缺失显示为横线。服务配置中使用 `limits` 修改阈值，显式设置阈值的字段也变为必填。预分配显存可能造成利用率长期偏高，应使用实际业务观测值校准。

取各指标与阈值比值的最大值。低于 50% 时遵循手动上限。达到 50% 时并发减半，至少 1 路且最多每秒 2 条。达到 75% 时单并发，每两秒最多 1 条。任一指标达到阈值、服务离线或读数异常时停止新发送，保留在途请求。推理请求异常后退让 5 秒。自动恢复需两个时间戳递增的正常样本。人工暂停必须手工继续，停止会结束后续发送。任务历史的完整率按已校验样本数除以推理成功数计算，输入库的已发送数按有结果记录的序号去重。

活跃发送端每个入口约每秒采样一次，页面每 5 秒刷新，二者共享采样缓存。采样间隔内的突发流量、在途请求和写盘均可能影响业务。客户端不能提供 GPU 资源隔离或调度优先级保证。

## 按请求标记

Web 发送推理请求时加入 `X-Hidden-States-Capture: true` 和 `X-Request-Id: hs_<32位小写十六进制>`。只有聊天接口支持请求体中的 request_id 时才配置 `request_id_body: true`。服务方网关需要校验采集方身份，为普通请求移除保留标记，并把采集 ID 透传到响应和两侧 worker。请求 ID 只用于关联，不能用作鉴权。

新版镜像的服务所有者可设置 `VLLM_HS_MARKED_ONLY=1` 与 `VLLM_HS_OVERFLOW=drop`。该模式拒绝阻塞策略，匹配上述 ID、可选的 chatcmpl- 前缀及连字符分隔的 worker 后缀。全普通批次跳过拷贝，混合批次在 CPU 写盘前过滤普通请求，同时重建偏移、掩码和长度。模型前向仍会计算辅助层，混合批次仍有暂存开销。

旧镜像或未启用筛选时仍采用原有整批采集行为。仅发送请求头不能改变旧镜像。服务方未透传 ID 时，筛选模式会跳过该请求，Web 端会报告采集缺失。平台不会修改现有业务模型配置。
