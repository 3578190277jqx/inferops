"use strict";

const question = "模型服务返回 HTTP 429，要核对哪些限制？";
const maxLogLength = 128_000;
const get = (id) => document.getElementById(id);
const form = get("trace-form");
const fields = get("request-fields");
const fileInput = get("log-file");
const sampleButtons = [...document.querySelectorAll("[data-sample]")];

const statusLabels = {
  confirmed: "来源已确认",
  needs_clarification: "需要补充证据",
  insufficient_evidence: "证据不足",
};
const findingLabels = {
  gateway_rejected_before_dispatch: "入口限流 · HTTP 429",
  dispatched_then_upstream_429: "上游限流 · HTTP 429",
  upstream_timeout_without_429: "上游超时 · 未观测到 429",
  no_matching_429: "未找到匹配的 429",
  dispatch_not_confirmed: "缺少上游派发记录",
  client_429_only: "仅观测到客户端 429",
  conflicting_dispatch_evidence: "网关与派发记录冲突",
};
const eventLabels = {
  gateway_rate_limited: "网关在转发前限流",
  upstream_dispatched: "请求已发往上游",
  upstream_response: "收到上游响应",
  upstream_timeout: "上游请求超时",
  client_response: "客户端收到响应",
};
const fieldLabels = {
  request_id: "Trace ID",
  window_start: "开始时间",
  window_end: "结束时间",
  jsonl: "助手日志",
};

let sample;
let retrySession;

function showError(message = "") {
  get("error").textContent = message;
  get("error").hidden = !message;
}

function setBusy(busy, message = "") {
  fields.disabled = busy;
  for (const button of sampleButtons) button.disabled = busy;
  get("feedback").textContent = message;
}

function clearResult() {
  get("empty").hidden = false;
  get("result").hidden = true;
  get("feedback").textContent = "";
  showError();
}

function selectSample(name) {
  for (const button of sampleButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.sample === name));
  }
}

async function readJson(path, payload) {
  const options = payload === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  };
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("连接不到 InferOps，请确认服务正在运行后重试。");
  }
  if (response.ok) return response.json();
  const { detail } = await response.json().catch(() => ({}));
  if (response.status === 404 && detail === "citation revision not indexed") {
    throw new Error("当前索引找不到这个版本的原文片段。可以重新诊断，查看当前手册对应的引用。");
  }
  if (detail?.code === "evidence_model_busy") {
    const seconds = Number(response.headers.get("Retry-After")) || 1;
    throw new Error(`证据模型正在处理其他请求，请至少等待 ${seconds} 秒后重试。`);
  }
  if (response.status === 503 || response.status === 502) {
    throw new Error("证据服务暂时不可用，请检查 Ollama 和本机模型后重试。");
  }
  if (response.status === 422) {
    const line = typeof detail === "string" && detail.match(/at line (\d+)$/);
    if (line) throw new Error(`日志第 ${line[1]} 行无法解析，请检查该行的事件格式。`);
    const field = Array.isArray(detail) && fieldLabels[detail[0]?.loc?.at(-1)];
    throw new Error(field ? `请检查${field}的格式。` : "请检查日志内容和时间窗。");
  }
  throw new Error(`InferOps 请求失败（HTTP ${response.status}），请重试。`);
}

function citationEntry(sessionId, citationId) {
  const entry = document.createElement("li");
  const details = document.createElement("details");
  const summary = document.createElement("summary");
  const code = document.createElement("code");
  code.textContent = citationId;
  const label = document.createElement("span");
  label.textContent = "查看原文";
  summary.append(code, label);
  const body = document.createElement("div");
  body.className = "citation-body";
  body.setAttribute("aria-live", "polite");
  details.append(summary, body);
  entry.append(details);

  let loading = false;
  details.addEventListener("toggle", async () => {
    if (!details.open || loading || body.querySelector("pre")) return;
    loading = true;
    body.textContent = "正在读取引用原文…";
    try {
      const path = `/evidence-sessions/${sessionId}/citations/${encodeURIComponent(citationId)}`;
      const chunk = await readJson(path);
      const excerpt = document.createElement("pre");
      excerpt.textContent = chunk.text;
      body.replaceChildren(excerpt);
    } catch (error) {
      body.textContent = error.message;
    } finally {
      loading = false;
    }
  });

  return entry;
}

function render({ finding, session }) {
  get("verdict").dataset.status = finding.status;
  get("finding-status").textContent = statusLabels[finding.status];
  get("finding-title").textContent = findingLabels[finding.reason] ?? statusLabels[finding.status];
  get("next-action").textContent = finding.next_action;
  const rows = finding.evidence.map((event) => {
    const row = document.createElement("li");
    const line = document.createElement("span");
    line.className = "line";
    line.textContent = `第 ${event.line} 行`;
    const data = document.createElement("div");
    data.textContent = eventLabels[event.event] ?? event.event;
    if (event.status !== null) data.append(` · HTTP ${event.status}`);
    const time = document.createElement("time");
    time.className = "event-time";
    time.dateTime = event.timestamp;
    time.textContent = event.timestamp;
    data.append(time);
    row.append(line, data);
    return row;
  });
  get("events").replaceChildren(...rows);
  get("no-events").hidden = rows.length > 0;

  get("answer").textContent = finding.source ? session.result.answer : "确认 429 来源后，可查看对应的手册建议。";
  get("citations").replaceChildren(...session.result.citations.map((citation) => citationEntry(session.session_id, citation)));
  get("session-id").textContent = session.session_id;
  get("empty").hidden = true;
  get("result").hidden = false;
}

function getSubmission() {
  const requestId = get("trace-id").value.trim();
  const start = get("start").value.trim();
  const end = get("end").value.trim();
  const log = get("logs").value;
  if (!requestId || /\s/u.test(requestId)) throw new Error("请填写一个不含空格的 Trace ID。");
  const hasTimezone = (value) => /(?:Z|[+-]\d{2}:\d{2})$/i.test(value);
  if (![start, end].every((value) => hasTimezone(value) && Number.isFinite(Date.parse(value)))) {
    throw new Error("请用带时区的时间，例如 2026-12-01T09:49:00Z。");
  }
  const duration = Date.parse(end) - Date.parse(start);
  if (start === end || duration < 0 || duration > 3_600_000) {
    throw new Error("结束时间须晚于开始时间，跨度不超过 1 小时。");
  }
  if (!log.trim()) throw new Error("请粘贴或导入助手日志。");
  if ([...log].length > maxLogLength) throw new Error("日志最多支持 128,000 字符，请缩小时间窗后截取日志。");
  return { request_id: requestId, window_start: start, window_end: end, jsonl: log, log_format: "lab" };
}

for (const button of sampleButtons) {
  button.addEventListener("click", async () => {
    clearResult();
    setBusy(true, "正在读取联调样例…");
    try {
      sample ??= await readJson("./spring-boot-sample.json");
      const name = button.dataset.sample;
      get("trace-id").value = sample.traces[name];
      get("start").value = sample.window_start;
      get("end").value = sample.window_end;
      get("logs").value = sample.log;
      selectSample(name);
      setBusy(false, "样例已就绪，点击开始诊断。");
      get("diagnose").focus({ preventScroll: true });
    } catch (error) {
      setBusy(false);
      showError(error.message);
    }
  });
}

form.addEventListener("input", (event) => {
  if (event.target === fileInput) return;
  selectSample();
  clearResult();
});

get("choose-file").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", async () => {
  const [file] = fileInput.files;
  if (!file) return;
  fileInput.value = "";
  showError();
  if (file.size > maxLogLength * 4) {
    showError("日志文件过大，请截取相关时段再导入。");
    return;
  }
  setBusy(true, "正在读取日志…");
  let log;
  try {
    log = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
  } catch {
    setBusy(false);
    showError("无法读取日志，请用 UTF-8 编码保存后重新导入。");
    return;
  }
  if ([...log].length > maxLogLength) {
    setBusy(false);
    showError("日志最多支持 128,000 字符，请截取相关时段再导入。");
    return;
  }
  get("logs").value = log;
  selectSample();
  clearResult();
  setBusy(false, `已导入 ${file.name}`);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (fields.disabled) return;
  clearResult();
  setBusy(true, "正在核对日志和手册，请稍候…");
  try {
    const payload = getSubmission();
    const signature = JSON.stringify(payload);
    if (retrySession?.signature !== signature) {
      const session = await readJson("/evidence-sessions", { question });
      retrySession = { id: session.session_id, signature };
    }
    const path = `/evidence-sessions/${retrySession.id}/log-evidence`;
    render(await readJson(path, payload));
    retrySession = undefined;
    setBusy(false, "诊断完成，结果已显示。");
    const title = get("result-title");
    title.focus({ preventScroll: true });
    if (window.matchMedia("(max-width: 820px)").matches) title.scrollIntoView({ block: "start" });
  } catch (error) {
    setBusy(false);
    showError(error.message);
  }
});
