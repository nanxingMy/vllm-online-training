import { dashboard } from "./monitor.js";
import { scheduler } from "./scheduler.js";
import { $, colors } from "./ui.js";
import { api } from "./api.js";
import { spark, chart } from "./charts.js";
const esc = (v) =>
  String(v ?? "").replace(/[&<>"']/g, (c) => "&#" + c.charCodeAt(0) + ";");
const states = { pending: "待审核", approved: "已通过", excluded: "已排除" };
const size = (b) =>
  b >= 1048576
    ? (b / 1048576).toFixed(2) + " MiB"
    : (b / 1024).toFixed(1) + " KiB";
const selected = new Set();
let items = [],
  page = 0,
  view = "samples",
  timer;
const sum = (a, fn) => a.reduce((n, s) => n + fn(s), 0);
const stats = (a) =>
  a.length +
  " 条样本 · " +
  sum(a, (s) => s.shape[0]) +
  " tokens · " +
  size(sum(a, (s) => s.size));
function notify(msg) {
  const box = $("toast");
  (document.querySelector("dialog[open]") || document.body).append(box);
  box.textContent = msg;
  box.hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => (box.hidden = true), 4000);
}
window.onunhandledrejection = (e) => notify(e.reason.message);
function metric(label, value, icon, i) {
  return (
    '<div class="metric"><svg viewBox="0 0 24 24" style="background:' +
    colors[i] +
    "13;color:" +
    colors[i] +
    '" stroke="currentColor" fill="none" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="' +
    icon +
    '"/></svg><div><small>' +
    label +
    "</small><b>" +
    value +
    "</b></div></div>"
  );
}
function filtered() {
  const q = $("search").value.trim().toLowerCase();
  return items.filter(
    (s) =>
      (!$("filter").value || s.status === $("filter").value) &&
      [s.prompt, s.reply, s.id, s.model_source]
        .join(" ")
        .toLowerCase()
        .includes(q),
  );
}
function render() {
  const a = filtered(),
    pages = Math.max(1, Math.ceil(a.length / 10));
  page = Math.max(0, Math.min(page, pages - 1));
  const part = a.slice(page * 10, page * 10 + 10);
  $("stats").innerHTML = [
    metric(
      "完整样本",
      items.length,
      "M12 3 2 8l10 5 10-5z M2 12l10 5 10-5 M2 16l10 5 10-5",
      0,
    ),
    metric(
      "审核通过",
      items.filter((s) => s.status === "approved").length,
      "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M8 12l3 3 5-6",
      1,
    ),
    metric(
      "有效 Tokens",
      sum(items, (s) => s.shape[0]).toLocaleString(),
      "M4 18v-5m5 5V6m5 12V9m5 9V3",
      3,
    ),
    metric(
      "样本占用",
      size(sum(items, (s) => s.size)),
      "M4 6a8 3 0 1 0 16 0 8 3 0 1 0-16 0v12a8 3 0 0 0 16 0V6 M4 12a8 3 0 0 0 16 0",
      2,
    ),
  ].join("");
  $("rows").innerHTML =
    part
      .map(
        (s) =>
          '<tr data-id="' +
          s.id +
          '"><td><input type="checkbox" aria-label="选择 ' +
          s.id +
          '" ' +
          (selected.has(s.id) ? "checked" : "") +
          "></td><td><strong>" +
          esc(s.prompt || "未解码样本") +
          "</strong><code>" +
          s.id.slice(0, 12) +
          "…</code></td><td>" +
          s.shape[0] +
          "</td><td>" +
          s.layers.join(" · ") +
          "</td><td>" +
          spark(s.spark) +
          "</td><td>" +
          size(s.size) +
          '</td><td><span class="badge ' +
          s.status +
          '">' +
          states[s.status] +
          '</span></td><td><button aria-label="查看样本">›</button></td></tr>',
      )
      .join("") || '<tr><td colspan="8" class="empty">暂无匹配样本</td></tr>';
  $("count").textContent = "共 " + a.length + " 条记录";
  $("page").textContent = page + 1 + " / " + pages;
  $("prev").disabled = !page;
  $("next").disabled = page + 1 >= pages;
  $("selection").textContent = selected.size
    ? "已选 " + selected.size + " 条"
    : "勾选样本后创建数据集";
  $("all").checked = part.length > 0 && part.every((s) => selected.has(s.id));
  $("all").indeterminate =
    !$("all").checked && part.some((s) => selected.has(s.id));
  $("all").onchange = (e) => {
    for (const s of part)
      e.target.checked ? selected.add(s.id) : selected.delete(s.id);
    render();
  };
}
$("rows").onclick = (e) => {
  const id = e.target.closest("tr")?.dataset.id;
  if (!id) return;
  if (e.target.closest("td").cellIndex === 0) {
    selected.has(id) ? selected.delete(id) : selected.add(id);
    render();
  } else openSample(items.find((s) => s.id === id));
};
$("search").oninput = $("filter").onchange = () => {
  page = 0;
  render();
};
$("prev").onclick = () => {
  page--;
  render();
};
$("next").onclick = () => {
  page++;
  render();
};
async function openSample(s) {
  const d = await api("samples/" + s.id);
  if (s.sha256 !== d.sha256) return notify("样本已变化，请刷新后重试");
  $("detail").innerHTML =
    '<div class="row"><h2>样本详情</h2><button class="close" aria-label="关闭">×</button></div><code>' +
    s.id +
    "</code>" +
    '<div class="card">' +
    esc(s.model_source) +
    " · " +
    s.dtype +
    " · [" +
    s.shape.join(" × ") +
    "]<br><code>" +
    esc(s.path) +
    "</code></div>" +
    '<h3>文本解码</h3><div class="message"><small>输入</small>　' +
    esc(s.prompt || "未匹配分词器或对话模板") +
    '</div><div class="message ai"><small>回复</small>　' +
    esc(s.reply || "无可见回复") +
    "</div>" +
    '<h3>各层隐藏状态 · RMS</h3><p>横轴为 Token 位置，纵轴为对数刻度。拖动滑块查看逐层数值。</p><svg id="plot" viewBox="0 0 565 186"></svg><input type="range" min="0" id="scrub" aria-label="Token 位置"><p id="pos"></p><div class="tabs" id="values"></div>' +
    '<h3>样本审核</h3><textarea id="note" rows="2" maxlength="500" placeholder="可选，记录质量问题或用途">' +
    esc(s.note) +
    '</textarea><div class="buttons"><select id="decision">' +
    Object.entries(states)
      .map(([k, v]) => '<option value="' + k + '">' + v + "</option>")
      .join("") +
    '</select><button class="primary" id="save">保存审核</button></div>';
  $("decision").value = s.status;
  $("drawer").showModal();
  $("drawer").scrollTop = 0;
  chart(s, d);
  $("save").onclick = async () => {
    await api("samples/" + s.id + "/review", {
      sha256: s.sha256,
      status: $("decision").value,
      note: $("note").value,
    });
    $("drawer").close();
    await refresh();
    notify("审核已保存");
  };
}
document.addEventListener("click", (e) => {
  if (e.target.closest(".close")) e.target.closest("dialog").close();
});
$("make").onclick = () => {
  const a = items.filter((s) => selected.has(s.id));
  if (!a.length) return notify("请先勾选审核通过的样本");
  if (a.some((s) => s.status !== "approved"))
    return notify("所选样本包含未通过项，请先打开详情完成审核");
  $("summary").textContent = stats(a);
  $("name").value = "";
  $("create").showModal();
};
$("newset").onsubmit = async (e) => {
  e.preventDefault();
  const samples = Object.fromEntries(
    items.filter((s) => selected.has(s.id)).map((s) => [s.id, s.sha256]),
  );
  await api("datasets", { name: $("name").value, samples });
  $("create").close();
  selected.clear();
  await refresh("datasets");
  notify("清单已生成");
};
async function refresh(target = view, service) {
  view = target;
  $("library").hidden = view !== "samples";
  $("sets").hidden = view !== "datasets";
  $("overview").hidden = view !== "monitor";
  $("scheduler").hidden = view !== "jobs";
  for (const tab of ["samples", "datasets", "jobs", "monitor"])
    $(tab).classList.toggle("active", view === tab);
  if (view === "jobs") return scheduler(undefined, service);
  if (view === "monitor") return dashboard((name) => refresh("jobs", name));
  if (view === "samples") {
    const data = await api("samples");
    items = data.items;
    for (const id of selected)
      if (!items.some((s) => s.id === id)) selected.delete(id);
    $("root").textContent = data.root + "/verified/";
    $("source").textContent = data.available ? "存储已连接" : "存储未连接";
    $("source").className = data.available ? "ok" : "";
    $("warnings").textContent = data.available
      ? data.errors.map((e) => e.id + " · " + e.reason).join("；")
      : "找不到 verified 目录，请检查挂载路径";
    render();
  } else {
    const sets = await api("datasets");
    $("list").innerHTML =
      sets
        .map((s) => {
          const url = "/api/datasets/" + s.id + "/manifest";
          return (
            '<article><div class="row"><h2>' +
            esc(s.name) +
            '</h2><span class="badge">' +
            s.samples.length +
            " 条样本</span></div><p>" +
            esc(s.samples[0].model) +
            " · " +
            stats(s.samples) +
            " · " +
            new Date(s.created).toLocaleString() +
            "</p><code>" +
            url +
            "</code><details><summary>查看文件清单</summary>" +
            s.samples
              .map((a) => "<p><code>" + esc(a.path) + "</code></p>")
              .join("") +
            '</details><div class="buttons"><button data-url="' +
            url +
            '">复制接口地址</button><a class="btn primary" href="' +
            url +
            '">下载 JSON</a></div></article>'
          );
        })
        .join("") ||
      '<article class="empty">还没有数据集。请在样本库中审核并勾选样本，然后点击「创建数据集」。</article>';
  }
}
$("list").onclick = async (e) => {
  if (e.target.dataset.url) {
    await navigator.clipboard.writeText(
      window.location.origin + e.target.dataset.url,
    );
    notify("已复制清单接口地址");
  }
};
$("monitor").onclick = () => refresh("monitor");
$("jobs").onclick = () => refresh("jobs");
$("samples").onclick = () => refresh("samples");
$("datasets").onclick = () => refresh("datasets");
$("refresh").onclick = () => refresh();
refresh();
