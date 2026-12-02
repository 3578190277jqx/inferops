# InferOps 自测入口

在 **InferOps 项目根目录**打开 PowerShell。脚本复用已有的 `.venv`、运维手册和事故样例。检索和诊断使用临时 SQLite 数据库，运行结束后由脚本清理。

## 自动化测试

```powershell
.\manual_tests\Run-Tests.ps1 -Mode unit
```

这组测试不依赖 Ollama。用例覆盖索引更新、模型调用错误、事故判断和回放。

## 实测检索与 429 事故

如果本机 Ollama 已监听 `127.0.0.1:11434`，可以直接运行测试。否则在第一个窗口启动它，看到监听成功后保持窗口打开。

```powershell
.\manual_tests\Start-Ollama.ps1 -Port 11434
```

在第二个窗口进入同一个项目根目录，从下面选一条执行。

```powershell
.\manual_tests\Run-Tests.ps1 -Mode retrieval -OllamaUrl 'http://127.0.0.1:11434'
.\manual_tests\Run-Tests.ps1 -Mode incident -OllamaUrl 'http://127.0.0.1:11434'
.\manual_tests\Run-Tests.ps1 -Mode evidence -OllamaUrl 'http://127.0.0.1:11434'
.\manual_tests\Run-Tests.ps1 -Mode evidence-chat -OllamaUrl 'http://127.0.0.1:11434'
.\manual_tests\Run-Tests.ps1 -Mode all -OllamaUrl 'http://127.0.0.1:11434'
```

| 模式 | 验证内容 | 当前预期 |
| --- | --- | --- |
| `retrieval` | 用本机 BGE-M3 复测三种检索和上游 429 限额段落 | 4 条手册题的向量与混合检索命中首位。关键词检索有 3 条要求首位，网关手册含跨文档说明的一条要求前 2 位。限额段落进入混合检索前 5 位 |
| `incident` | 用现有 429 模拟事故跑 LangGraph，生成规则摘要并回放 | `upstream_rate_limited`、`OBS-1`、`Retry-After` 手册引用、`回放一致 True` |
| `evidence` | 用本机 BGE-M3 和 `qwen2.5:7b` 评测证据问答 | 可答 5/5、正确追问 1/1、正确拒答 3/3。实际结果不符合标签时返回失败退出码 |
| `evidence-chat` | 在当前终端提问，再补充 429 来源 | 输入「模型服务返回 HTTP 429，要核对哪些限制？」后，按 `1` 查看供应商限额、按 `2` 查看网关限额。可重新问同一句验证另一条路径。输入 `/exit` 退出 |
| `all` | 跑自动化测试、检索和事故回放 | 全部通过 |

测试完成后，在自己启动 Ollama 的窗口按 `Ctrl+C` 停止服务。

索引重建时，一级标题会加入检索文本。引用仍使用手册原文、行号和版本。旧 SQLite 索引打开后可继续查询，重建后使用带标题的检索文本和向量。

## HTTP 两轮问答

在 InferOps 根目录的第一个窗口启动服务。需要本机 Ollama、`bge-m3:latest` 和 `qwen2.5:7b`。HTTP 服务监听 `127.0.0.1:8765`，索引和会话默认保存在项目的 `.inferops/http/`。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m inferops.server
```

在第二个 PowerShell 窗口提问。收到 `needs_clarification` 后，可以用第一窗口的 `Ctrl+C` 停止服务，再用同一命令启动，然后补充来源。

```powershell
$base = 'http://127.0.0.1:8765'
$question = @{ question = '模型服务返回 HTTP 429，要核对哪些限制？' } | ConvertTo-Json
$pending = Invoke-RestMethod "$base/evidence-sessions" -Method Post -ContentType 'application/json; charset=utf-8' -Body $question
$pending.result

$session = "$base/evidence-sessions/$($pending.session_id)"
$confirmation = @{ source = 'upstream-429' } | ConvertTo-Json
$answered = Invoke-RestMethod "$session/source" -Method Put -ContentType 'application/json; charset=utf-8' -Body $confirmation
$answered.result
Invoke-RestMethod $session
```

验证网关路径时，新建一个会话并提交 `gateway-429`。相同来源的重复确认返回已保存的结果。改用另一来源时返回 HTTP 409，未知会话返回 HTTP 404，入参无效返回 HTTP 422。模型不可用返回 HTTP 503，模型判定格式无效返回 HTTP 502。确认失败后可用同一个会话重新提交。OpenAPI 合约可在 `/openapi.json` 获取。

## 从 JSONL 日志判断 429 来源

在 InferOps 根目录使用下面的命令。样例采用模拟日志，检查可离线完成。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m manual_tests.check_log_429 `
  --log examples/rate_limit_events.jsonl --request-id upstream-001 `
  --window-start 2026-11-28T09:00:00Z --window-end 2026-11-28T09:01:00Z
```

每条记录有 `timestamp`、`request_id` 和 `event`。响应事件需提供整数 `status`。`gateway_rate_limited` 表示网关明确记录在派发前因限流拒绝。用带时区的时间戳和不含空白的请求 ID，时间窗含起止时间且最长一小时。格式错误会报告文件行号。

| 请求 ID | 结果 | 原始行号 |
| --- | --- | --- |
| `upstream-001` | `confirmed`，先派发再收到上游 429 | 4、3 |
| `gateway-001` | `confirmed`，网关转发前拒绝 | 1 |
| `client-001` | `needs_clarification`，时间窗内仅有客户端 429 | 6 |
| `conflict-001` | `needs_clarification`，拒绝与派发记录冲突 | 7、8 |
| `orphan-001` | `needs_clarification`，派发晚于上游响应 | 10 |
| `unseen-001` | `insufficient_evidence`，无匹配的 429 | 无 |

### 用日志续答 HTTP 会话

启动本地 HTTP 服务后，在 InferOps 根目录打开第二个 PowerShell 窗口。先建一个待确认会话，再提交对应请求的 JSONL。

```powershell
$base = 'http://127.0.0.1:8765'
$contentType = 'application/json; charset=utf-8'
$question = @{ question = '模型服务返回 HTTP 429，要核对哪些限制？' } | ConvertTo-Json
$pending = Invoke-RestMethod "$base/evidence-sessions" -Method Post -ContentType $contentType -Body $question
$session = "$base/evidence-sessions/$($pending.session_id)"
$submission = @{
    request_id = 'upstream-001'
    window_start = '2026-11-28T09:00:00Z'
    window_end = '2026-11-28T09:01:00Z'
    jsonl = Get-Content -LiteralPath 'examples/rate_limit_events.jsonl' -Raw -Encoding utf8
} | ConvertTo-Json -Compress
$reply = Invoke-RestMethod "$session/log-evidence" -Method Post -ContentType $contentType -Body $submission
$reply.finding.evidence | Format-Table line, request_id, event, status
$reply.session.result
(Invoke-RestMethod $session).log_evidence
```

用新会话把 `request_id` 换成 `gateway-001` 可验证网关路径。换成 `conflict-001` 时，会话继续等待确认。请求中的 JSONL 字段最多 128,000 字符，格式错误返回 HTTP 422 并标明行号。

`finding` 是本次提交的分析结果，`session.log_evidence` 是实际用于完成会话的证据。首次确认时，答案和证据在同一事务内保存。已确认的来源相同时回读保存结果，提交不同来源返回 HTTP 409。

## 本地监控

启动 InferOps HTTP 服务后，在第二个 PowerShell 窗口检查进程、依赖和指标。

```powershell
$base = 'http://127.0.0.1:8765'
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/ready"
(Invoke-WebRequest "$base/metrics").Content
```

`/health` 检查应用进程。`/ready` 用一次 Ollama 请求检查嵌入模型和回答模型是否已安装，HTTP 客户端的连接和读取超时均为 2 秒。依赖不可用或缺少模型时返回 503。模型加载和推理性能需要通过实际请求验证。

运行一次日志续答后，`/metrics` 会包含该接口的请求计数和延迟直方图。指标按方法、路由模板和状态码聚合，探针流量排除在请求指标之外。计数保存在当前服务进程内。

Prometheus 抓取 `/metrics` 后，可以使用下面的查询查看近 5 分钟每条路由的请求速率和 p95 应用响应耗时。

```promql
sum by (route) (rate(inferops_http_requests_total[5m]))
histogram_quantile(
  0.95,
  sum by (le, route) (rate(inferops_http_request_duration_seconds_bucket[5m]))
)
```

## HTTP 日志续答压测

启动独立的本地 InferOps 实例，再在项目根目录运行。脚本固定使用 `upstream-001` 的模拟日志，每个用例创建一个新会话并提交日志。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m manual_tests.check_http_load --requests 8 --concurrency 1
.\.venv\Scripts\python.exe -B -X utf8 -m manual_tests.check_http_load --requests 8 --concurrency 2
```

默认连接 `127.0.0.1:8765`，用 `--api-url` 指定其他本机端口。每组有一个预热用例，随后读取计数基线。报告按状态码对照两条业务路由的服务端计数增量和客户端观测。使用独立实例时，同一路由的其他流量不会影响核对。报告还会校验答案状态、引用和日志证据。一旦用例失败或计数不一致，脚本返回失败退出码。

| 并发 | 成功用例 | 吞吐（用例/秒） | p50（ms） | p95（ms） |
| --- | --- | --- | --- | --- |
| 1 | 8/8 | 4.92 | 200.40 | 241.48 |
| 2 | 8/8 | 7.28 | 261.90 | 324.73 |

以上为本机单轮小样本。两组均观测到建会话 HTTP 201 增加 8、提交日志 HTTP 200 增加 8。延迟分位数按成功用例统计，计时从工作线程开始请求到收到并验证续答结果，包含两次 HTTP 请求。

### 查看日志续答的分段耗时

启动新版本服务并执行一条日志续答。Uvicorn 输出一条带 `session_id` 的 `log_evidence_stage_timing` JSON 日志。用下面的命令查看 Prometheus 已记录的阶段样本。

```powershell
(Invoke-WebRequest 'http://127.0.0.1:8765/metrics').Content -split "`n" |
    Select-String '^inferops_log_evidence_stage_duration_seconds_(count|sum)\{'
```

四个阶段分别是 `log_analysis` 日志关联、`retrieval` 检索、`model_selection` Ollama 证据选择和 `sqlite_write` 事务写入。每个实际执行的阶段用 `perf_counter()` 计时。Prometheus 直方图单位为秒，单次日志显示毫秒。计时覆盖相应阶段，HTTP 总耗时还包含路由校验、数据库读取和响应构造。

重复提交已确认会话时，日志关联仍会执行。已保存的结果会直接读回，所以本次阶段日志只出现 `log_analysis`。压测的 HTTP 计数差以预热结束后的采样为基线，服务端阶段指标会照常累计预热流量。

当前压测报告的 `stage_metrics` 也按预热后的基线计算。它用直方图的 `_sum` 和 `_count` 增量给出每个阶段的样本数和平均耗时。阶段指标缺失、计数回退或样本数超出本轮可能范围时，`stage_counts_consistent` 为 `false`，自测返回失败退出码。

2026-11-29 按并发 1、2、2、1 的顺序复测，每轮 8 条正式用例。下表的阶段平均值为同一并发下两轮报告均值。端到端 p95 给出两轮各自 p95 的范围。

| 并发 | 成功用例 | 日志关联均值（ms） | 检索均值（ms） | 模型证据选择均值（ms） | SQLite 写入均值（ms） | 端到端 p95 范围（ms） |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 16/16 | 0.11 | 24.79 | 107.50 | 4.03 | 196.60–202.00 |
| 2 | 16/16 | 0.12 | 47.31 | 139.63 | 4.97 | 308.53–309.16 |

每轮各阶段均有 8 个样本。阶段耗时来自服务端单个日志续答请求，端到端耗时来自客户端的建会话和日志续答两次请求。

### 验证证据模型过载保护

在第一个 PowerShell 窗口启动独立实例，将模型并发设为 1。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m inferops.server --port 8766 --data-dir '..\..\work\inferops-overload-demo' --model-concurrency 1
```

在第二个窗口运行并发 4 的 HTTP 压测。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m manual_tests.check_http_load --api-url 'http://127.0.0.1:8766' --requests 8 --concurrency 4
```

发生重叠时，超过槽位的请求会得到 `503`、错误码 `evidence_model_busy` 和 `Retry-After: 1`。压测把这类响应计入失败并保留指标对账结果。客户端可以等待一秒，再把同一份日志提交到原会话。模型超时仍使用原来的服务不可用响应。

默认配置为每进程 2 个证据模型槽位，覆盖三条证据问答写入路由的模型证据选择。入站请求、检索和嵌入调用各自由现有服务路径处理。关闭独立实例用 `Ctrl+C`。

### 对比客户端过载重试

用上面的 1 槽位实例，在第二个窗口分别运行基线组和重试组。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m manual_tests.check_http_load --api-url 'http://127.0.0.1:8766' --requests 8 --concurrency 4 --model-busy-retries 0
.\.venv\Scripts\python.exe -B -X utf8 -m manual_tests.check_http_load --api-url 'http://127.0.0.1:8766' --requests 8 --concurrency 4 --model-busy-retries 3
```

`--model-busy-retries` 默认 0，每个用例最多可设为 3。只有日志续答返回 `503 evidence_model_busy` 且带有 0–5 秒的 `Retry-After` 时，脚本才等待并向原会话重新提交。同一个会话只创建一次，报告按每次 HTTP 提交累计状态码，并用日志提交次数校验阶段样本上限。

| 策略 | 成功用例 | 遇到过载的用例 | 恢复用例 | 日志提交次数 | 成功用例 p95（ms） |
| --- | --- | --- | --- | --- | --- |
| 关闭重试 | 2/8 | 6 | 0 | 8 | 285.87 |
| 最多重试 3 次 | 8/8 | 3 | 3 | 14 | 3371.64 |

以上为本机 1 槽位、并发 4 的单轮对照。开启组发起 6 次重试，两组的 HTTP 计数和阶段样本均通过对账。p95 的成功样本分别为 2 条和 8 条，重试等待计入用例耗时。

### 混合场景压测

用默认的 2 个模型槽位启动服务，在项目根目录运行。脚本按上游 429、网关 429、仅客户端 429、冲突日志的顺序轮流提交。用例数为 4 的倍数时，四种场景各占四分之一。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m manual_tests.check_http_load --workload mixed --requests 16 --concurrency 4 --model-busy-retries 3
```

对于明确来源的两类，压测检查引用来自对应手册，返回的会话包含采用的日志证据。对于仅客户端 429 和冲突日志，压测检查原因码和待确认状态。模型链路的阶段样本上限按明确来源用例的提交次数计算。

| 场景 | 成功用例 | 本轮 p95（ms） |
| --- | --- | --- |
| 上游 429 | 4/4 | 1360.56 |
| 网关 429 | 4/4 | 1227.76 |
| 仅客户端 429 | 4/4 | 87.59 |
| 冲突日志 | 4/4 | 70.84 |

本机一轮共完成 16 条正式用例。两条过载用例通过重试恢复，共产生 18 次日志提交。日志分析记录 18 个样本，模型证据选择阶段记录 10 个样本，其中包含 2 次槽位满的尝试，SQLite 写入记录 8 个样本。每类只有 4 条，p95 反映本轮尾部观测。
## 一键面试演示

在 InferOps 根目录运行。需要本机 Ollama 已启动并安装 `bge-m3:latest` 和 `qwen2.5:7b`。

```powershell
.\manual_tests\Run-Demo.ps1
```

脚本启动一个临时本机 HTTP 服务，依次演示上游 429 带引用续答、日志冲突保持待确认，以及 8 条混合负载压测。输出 JSON 中的 `confirmed` 和 `conflict` 包含日志行号、会话结果和下一步排查动作，`benchmark` 包含计数与耗时，`slowest_stage` 显示本轮平均耗时最高的已采样阶段。整体通过时 `status` 为 `passed`。

临时服务自动选择本机端口，SQLite 使用项目 `.inferops/` 下的临时目录。脚本结束时关闭该服务并清理临时目录。Ollama 使用其他本机端口时可传入 `-OllamaUrl`。

## 实验室助手接入验收

Spring Boot 助手通过 `inferops.assistant` 日志记录 `INFEROPS_AI_EVENT`。字段白名单为 `timestamp`、`traceId`、`event` 和可选的 `status`。InferOps 的日志提交接口接受 `log_format: "lab"`，将 `traceId` 映射为 `request_id`，并保留日志文件原始行号。

从 InferOps 根目录运行以下命令，可让实验室后端的 Maven 测试导出三类日志，再通过本机 Ollama 和 InferOps HTTP 入口验证。Java 测试用 Spring MockRestServiceServer 模拟上游响应和超时。

```powershell
$env:JAVA_HOME = 'E:\jdk17'
$maven = 'E:\jetbrains\IntelliJ IDEA\plugins\maven\lib\maven3\bin\mvn.cmd'
$lab = 'E:\codex\lab-backend\pom.xml'
New-Item -ItemType Directory -Path '.inferops' -Force | Out-Null
$fixture = Join-Path (Resolve-Path '.inferops').Path 'lab-assistant-test.log'
& $maven -o -f $lab '-Dtest=AssistantTelemetryIntegrationTest' "-Dinferops.evidence.output=$fixture" test
if ($LASTEXITCODE -ne 0) { throw '实验室后端验证失败' }
.\.venv\Scripts\python.exe -B -X utf8 -m manual_tests.check_lab_integration --lab-log $fixture
```

预期上游 429 和实验室助手入口限流均返回相应手册的引用。超时用例保持待确认，分析结果带超时记录的原始行号。

排查实际运行日志时，使用 `manual_tests.check_log_429 --log-format lab`，传入日志文件、响应头中的 `X-Trace-Id` 和对应时间窗。HTTP 方式在现有 `/evidence-sessions/{session_id}/log-evidence` 请求中附上同一个 Trace ID、时间窗、日志文本和 `log_format`。

### 本机 HTTP Trace ID 联调

#### 从浏览器演示

保持本机 Ollama 监听 `127.0.0.1:11434`。在 InferOps 根目录打开 PowerShell，启动本机服务。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m inferops.server --data-dir .inferops/trace-demo
```

打开 [Trace ID 诊断](http://127.0.0.1:8765/trace/)，点「上游限流」，再点「开始诊断」。右侧会显示派发记录、上游 429 及对应的手册引用。点击「查看原文」可展开对应手册片段，引用编号标明手册版本和行号。切换到「上游超时」重复操作，查看超时证据和需要补充的信息。「入口限流」和「正常响应」可用于对照。四个样例来自下方 Spring Boot 本机 HTTP 测试，模型上游由测试夹具模拟。

用自己的日志时，填入助手 HTTP 响应头中的 `X-Trace-Id` 和带时区的起止时间。导入 UTF-8 日志文件，或粘贴包含 `INFEROPS_AI_EVENT` 的助手日志片段。保留换行，诊断结果中的行号以提交内容为准。页面的证据会话 ID 可用于通过现有 `GET /evidence-sessions/{id}` 回读结果。

`GET /evidence-sessions/{id}/citations/{citation_id}` 按会话已引用的完整编号查询当前索引，返回文档名、版本、起止行和原文片段。手册更新并重建索引后，如果索引里已没有旧版本，接口返回 404，页面可重新诊断以获取当前版本对应的引用。

#### 重新采集联调日志

在同一窗口复用上面的 Maven 和 Java 设置，改跑以下命令。Spring Boot 测试实例在本机随机端口加载真实助手控制器、Sa-Token 鉴权、Trace ID 过滤器和异常处理器。测试使用内存账号和模拟上游。

```powershell
$httpLog = Join-Path (Resolve-Path '.inferops').Path 'lab-assistant-http.log'
& $maven -o -f $lab '-Dtest=AssistantHttpTraceIntegrationTest' "-Dinferops.http.evidence.output=$httpLog" test
if ($LASTEXITCODE -ne 0) { throw '实验室 HTTP 联调失败' }
.\.venv\Scripts\python.exe -B -X utf8 -m manual_tests.check_lab_integration --lab-log $httpLog --trace-map "$httpLog.traces.json"
```

脚本从响应头拿到服务生成的 Trace ID，按 ID 将原始日志提交到 InferOps。入口限流和上游 429 各自给出手册引用，超时保持待确认，正常响应给出 `no_matching_429`。四个用例都校验会话回读。未带测试会话的助手请求返回 401。

