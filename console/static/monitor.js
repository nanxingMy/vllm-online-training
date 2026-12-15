import { $ } from "./ui.js";
import { api } from "./api.js";

const metrics = {
  running: ["运行请求", ""],
  waiting: ["等待请求", ""],
  kv_pct: ["KV Cache", "%"],
  gpu_pct: ["GPU 利用率", "%"],
  memory_pct: ["显存占用", "%"],
  ttft_ms: ["首 Token 延迟", " ms"],
  tpot_ms: ["每 Token 延迟", " ms"],
};
const levels = {
  idle: "正常",
  low: "低负载",
  medium: "中负载",
  high: "高负载",
  unknown: "指标不可用",
  offline: "离线",
  recovering: "恢复观察",
};
let timer,
  version = 0;
function node(tag, text, style) {
  const item = document.createElement(tag);
  item.textContent = text;
  if (style) item.className = style;
  return item;
}
function render({ nodes, summary }, select) {
  const cards = $("summaryCards");
  cards.replaceChildren();
  const available = nodes.filter((n) => n.status === "idle").length;
  for (const [label, value] of [
    ["可发送服务", available + " / " + nodes.length],
    ["推理成功", summary.succeeded],
    ["有效样本", summary.captured],
    [
      "采集完整率",
      summary.succeeded
        ? ((100 * summary.captured) / summary.succeeded).toFixed(1) + "%"
        : "—",
    ],
  ]) {
    const card = node("article", "");
    card.append(node("small", label), node("h2", value));
    cards.append(card);
  }
  const services = $("services");
  services.replaceChildren();
  if (!nodes.length)
    services.append(
      node("article", "尚未注册服务。请在 Web 主机配置 HS_SERVICES。"),
    );
  for (const service of nodes) {
    const { values, level, reason, timestamp } = service.load;
    const card = node("article", "");
    const header = node("div", "", "row");
    const action = node(
      "button",
      service.status === "busy" ? "查看任务" : "创建采集",
      "primary",
    );
    action.disabled = !["busy", "idle"].includes(service.status);
    action.onclick = () => select(service.name);
    header.append(
      node("h2", service.name),
      node("span", levels[level], "level " + level),
      node("span", "", "spacer"),
      action,
    );
    const grid = node("div", "", "load-grid");
    for (const [key, [label, unit]] of Object.entries(metrics)) {
      const cell = node("div", "");
      const value = values[key];
      cell.append(
        node("small", label),
        node(
          "strong",
          value === undefined ? "—" : Number(value.toFixed(2)) + unit,
        ),
      );
      const bar = node("progress", "");
      bar.max = service.limits[key];
      bar.value = value ?? 0;
      bar.title = "暂停阈值 " + bar.max + unit;
      bar.setAttribute("aria-label", label);
      cell.append(bar);
      grid.append(cell);
    }
    card.append(
      header,
      node("p", service.label + " · " + reason),
      grid,
      node(
        "small",
        timestamp
          ? "指标采样于 " +
              new Date(timestamp * 1000).toLocaleString() +
              " · 进度条表示距暂停阈值的比例"
          : "暂无有效采样，暂停发送",
      ),
    );
    services.append(card);
  }
}
export async function dashboard(select) {
  clearTimeout(timer);
  const id = ++version;
  $("reload").onclick = async () => {
    await api("services/reload", {});
    await dashboard(select);
  };
  async function update() {
    if (id !== version || $("overview").hidden) return;
    try {
      const result = await api("jobs");
      if (id === version) render(result, select);
    } catch {
      if (id === version) {
        $("summaryCards").replaceChildren();
        $("services").textContent = "读取监测数据失败，稍后重试";
      }
    } finally {
      if (id === version) timer = setTimeout(update, 5000);
    }
  }
  await update();
}
