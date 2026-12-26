import { $ } from "./ui.js";
import { api } from "./api.js";

const labels = {
  idle: "可发送",
  busy: "占用中",
  offline: "不可用",
  checking: "校验中",
  running: "执行中",
  done: "全部采集",
  partial: "部分或全部缺失",
  exporting: "拼接校验中",
  paused: "已暂停",
  stopping: "正在停止",
  stopped: "已停止",
  interrupted: "服务中断",
  failed: "执行失败",
  unknown: "监测异常",
  high: "业务繁忙",
  recovering: "恢复观察",
  unavailable: "节点不可用",
};
let datasets = [],
  selected = "",
  timer,
  revision = 0,
  submitting = false;

function element(tag, text) {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
}
function current() {
  return datasets.find((s) => s.id === $("dataset").value);
}
function bounds() {
  const first = $("first").valueAsNumber,
    last = $("last").valueAsNumber;
  if (
    !current() ||
    !Number.isInteger(first) ||
    !Number.isInteger(last) ||
    first < 1 ||
    last < first ||
    last > current().count
  )
    return;
  return { dataset: current().id, first, last };
}
function preview() {
  const range = bounds();
  $("send").disabled = !range || !selected || submitting;

  $("span").style.width = "0";
  if (!range) {
    $("estimate").textContent = current()
      ? "请输入有效的起止序号"
      : "请先导入原始 JSONL 文件";
    return;
  }
  const { first, last } = range;
  const length = current().count;
  $("span").style.marginLeft = (100 * (first - 1)) / length + "%";
  $("span").style.width = (100 * (last - first + 1)) / length + "%";
  $("estimate").textContent =
    "已选 " + (last - first + 1) + " / " + length + " 条原始请求";
}
function reset() {
  const length = current()?.count || 0;
  for (const id of ["first", "last"]) {
    $(id).max = length;
    $(id).disabled = !length;
    $(id).value = length ? (id === "first" ? 1 : length) : "";
  }
  preview();
}

function render({ nodes, jobs }) {
  const available = nodes.filter((n) => n.status === "idle");
  if (!available.some((n) => n.name === selected)) selected = "";
  $("availability").textContent =
    available.length + " / " + nodes.length + " 可发送";
  $("nodes").replaceChildren();
  if (!nodes.length)
    $("nodes").append(element("p", "尚未配置模型服务，请设置 HS_SERVICES。"));
  for (const n of nodes) {
    const button = element("button", "");
    button.type = "button";
    button.disabled = n.status !== "idle";
    button.setAttribute("aria-pressed", n.name === selected);
    const state = element("span", labels[n.status]);
    state.className = n.status;
    button.append(
      element("strong", n.name),
      state,
      element("small", n.label + " · " + n.load.reason),
    );
    button.onclick = () => {
      selected = n.name;
      $("tokens").value = n.max_tokens;
      render({ nodes, jobs });
    };
    $("nodes").append(button);
  }
  const chosen = available.find((n) => n.name === selected);
  if (chosen) {
    $("tokens").max = chosen.max_tokens;
    $("tokens").value = Math.min(
      $("tokens").valueAsNumber || chosen.max_tokens,
      chosen.max_tokens,
    );
  }
  $("history").replaceChildren();
  if (!jobs.length) $("history").append(element("p", "暂无任务记录"));
  for (const job of jobs) {
    const row = element("div", "");
    row.className = "jobline";
    row.append(
      element("strong", job.node),
      element("span", job.title || job.name),
      element("span", "第 " + job.first + " – " + job.last + " 条"),
      element("small", new Date(job.created).toLocaleString()),
      element(
        "b",
        job.hold && job.status === "running" ? "自动暂停" : labels[job.status],
      ),
    );
    const totals = element(
      "div",
      "发送 " +
        job.sent +
        " · 推理成功 " +
        job.succeeded +
        " · 失败 " +
        job.failed +
        " · 已采集 " +
        job.captured,
    );
    if (["done", "partial", "stopped"].includes(job.status))
      totals.append(" · 缺失 " + (job.succeeded - job.captured));
    if (job.status === "running" || job.status === "paused") {
      totals.append(
        " · 在途 " +
          job.inflight +
          " · 并发上限 " +
          job.current_parallel +
          " · " +
          (job.current_rate
            ? job.current_rate + " 条/秒"
            : job.current_parallel
              ? "不限速"
              : "等待"),
      );
      if (job.hold && job.status === "running")
        totals.append(element("strong", job.hold));
    } else if (
      job.succeeded &&
      ["done", "partial", "stopped"].includes(job.status)
    ) {
      totals.append(
        " · 完整率 " + ((job.captured * 100) / job.succeeded).toFixed(1) + "%",
      );
    }
    totals.className = "progress";
    const link = element("a", "请求明细");
    link.href = "/api/jobs/" + job.id + "/results";
    link.download = job.id + ".json";
    totals.append(link);
    if (["running", "paused"].includes(job.status)) {
      for (const action of [
        job.status === "running" ? "pause" : "resume",
        "stop",
      ]) {
        const btn = element(
          "button",
          { pause: "暂停", resume: "继续", stop: "停止" }[action],
        );
        btn.onclick = async () => {
          if (
            action === "stop" &&
            !window.confirm("停止发送剩余请求？已发出的请求会继续完成。")
          )
            return;
          await api("jobs/" + job.id + "/" + action, {});
          await scheduler();
        };
        totals.append(btn);
      }
    }
    row.append(totals);
    row.title = job.id;
    $("history").append(row);
  }
  preview();
}
function updateInputs(data, datasetId) {
  const previous = $("dataset").value;
  if (
    !datasetId &&
    $("dataset").options.length &&
    JSON.stringify(data) === JSON.stringify(datasets)
  )
    return;
  datasets = data;
  $("dataset").replaceChildren();
  for (const s of datasets) {
    const option = element(
      "option",
      s.name +
        " · " +
        s.count +
        " 条 · 已发送 " +
        s.sent +
        " · 剩余 " +
        (s.count - s.sent) +
        " · " +
        s.id.slice(0, 8),
    );
    option.value = s.id;
    $("dataset").append(option);
  }
  if (!datasets.length) $("dataset").append(element("option", "暂无数据集"));
  $("dataset").disabled = !datasets.length;
  if (datasets.some((s) => s.id === (datasetId || previous)))
    $("dataset").value = datasetId || previous;
  if (previous !== $("dataset").value || !current() || datasetId) reset();
}

async function refreshReplay() {
  try {
    const state = await api("replay");
    const names = {
      enabled: "记录中",
      disabled: "已关闭",
      starting: "正在开启",
      stopping: "正在关闭",
      partial: "部分确认",
      unavailable: "记录端不可用",
    };
    const session = state.recording || {};
    const reasons = {
      manual: "手动停止",
      duration_seconds: "已到时",
      max_samples: "已达条数上限",
    };
    const details = [names[state.dataset], "累计 " + state.count + " 条"];
    if (session.max_samples)
      details.push(
        "本轮已分配 " + session.reserved + " / " + session.max_samples + " 条",
      );
    if (session.stop_reason) details.push(reasons[session.stop_reason]);
    else if (session.expires_at && state.dataset === "enabled")
      details.push(
        "截止 " + new Date(session.expires_at * 1000).toLocaleString(),
      );
    $("recordStatus").textContent = details.join(" · ");
    const active = ["starting", "enabled", "partial", "stopping"].includes(
      state.dataset,
    );
    for (const input of $("recordOptions").querySelectorAll("input")) {
      input.disabled = active;
      if (active) input.value = session[input.name] ?? "";
    }
    $("recordStart").disabled = state.dataset !== "disabled";
    $("recordStop").disabled = ["disabled", "stopping"].includes(state.dataset);
    $("replayStatus").textContent =
      (state.node || "未绑定回放服务") +
      " · " +
      state.message +
      " · 本轮已验证 " +
      state.saved +
      " 条 · 去重 " +
      (state.deduplicated || 0) +
      " 条 · 跳过 " +
      state.skipped +
      " 条 · 层数据不完整 " +
      (state.incomplete || 0) +
      " 条 · 已取消 " +
      (state.cancelled || 0) +
      " 条";
    $("replayStart").disabled = state.running || !state.node;
    $("replayStop").disabled = !state.running;
  } catch {
    $("replayStatus").textContent = "采集控制暂不可用";
  }
}

$("recordOptions").onsubmit = async (event) => {
  event.preventDefault();
  if ($("recordStart").disabled) return;
  const options = {};
  for (const [name, value] of new FormData(event.currentTarget)) {
    if (value !== "") options[name] = Number(value);
  }
  if (!(options.sample_rate > 0)) {
    $("recordStatus").textContent = "采样比例必须大于 0 且不超过 1";
    return;
  }
  $("recordStart").disabled = true;
  try {
    await api("dataset/start", options);
    await refreshReplay();
  } catch (error) {
    $("recordStatus").textContent = error.message;
    $("recordStart").disabled = false;
  }
};

for (const [button, route] of Object.entries({
  recordStop: "dataset/stop",
  replayStart: "replay/start",
  replayStop: "replay/stop",
})) {
  $(button).onclick = async () => {
    try {
      await api(route, {});
      await refreshReplay();
    } catch (error) {
      $(button === "recordStop" ? "recordStatus" : "replayStatus").textContent =
        error.message;
    }
  };
}

async function poll(id, datasetId) {
  if (id !== revision || $("scheduler").hidden) return;
  try {
    void refreshReplay();
    const result = await api("jobs");
    const inputs = await api("inputs");
    if (id === revision) {
      updateInputs(inputs, datasetId);
      render(result);
    }
  } catch {
    if (id === revision) {
      render({ nodes: [], jobs: [] });
      $("nodes").textContent = "数据读取失败，正在重试";
    }
  } finally {
    if (id === revision) timer = setTimeout(() => poll(id), 5000);
  }
}
export async function scheduler(datasetId, service) {
  if (service) selected = service;
  clearTimeout(timer);
  $("send").disabled = true;
  await poll(++revision, datasetId);
}
$("dataset").onchange = reset;
$("first").oninput = $("last").oninput = preview;
$("dispatch").onsubmit = async (e) => {
  e.preventDefault();
  const range = bounds();
  if (!range || !selected || submitting) return;
  if (
    !window.confirm(
      "从 Web 向 " +
        selected +
        " 发送「" +
        current().name +
        "」第 " +
        range.first +
        " 至 " +
        range.last +
        " 条？",
    )
  )
    return;
  submitting = true;
  preview();
  try {
    await api("jobs", {
      node: selected,
      title: $("title").value,
      max_tokens: $("tokens").valueAsNumber,
      ...range,
      parallel: $("parallel").valueAsNumber,
      rate: $("rate").valueAsNumber,
    });
    selected = "";
  } finally {
    submitting = false;
    await scheduler();
  }
};

$("import").onclick = () => $("upload").click();
$("upload").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  e.target.value = "";
  const form = new FormData();
  form.append("file", file);
  const response = await fetch("/api/inputs", { method: "POST", body: form });
  const result = await response.json().catch(() => ({}));
  if (!response.ok)
    throw Error(
      result.error || "导入失败，请检查文件格式及大小（最大 64 MiB）",
    );
  await scheduler(result.id);
};
