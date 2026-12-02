import argparse
from datetime import timedelta
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import httpx

from inferops.http_benchmark import CREATE_ROUTE, EVIDENCE_ROUTE, QUESTION
from inferops.log_evidence import LogEvent, normalize_lab_logs
from inferops.ollama import Ollama
from inferops.server import PROJECT, build_local_app
from manual_tests.run_demo import temporary_server


LAB_CASES = (
    ("lab-gateway-001", "gateway-429", "gateway_rejected_before_dispatch"),
    ("lab-upstream-001", "upstream-429", "dispatched_then_upstream_429"),
    ("lab-timeout-001", None, "upstream_timeout_without_429"),
)
NORMAL_CASE = ("lab-normal-001", None, "no_matching_429")


def verify_lab_evidence(client: httpx.Client, raw_log: str, trace_map: dict[str, str] | None = None) -> list[dict]:
    records = [
        LogEvent.model_validate_json(line)
        for line in normalize_lab_logs(raw_log.splitlines(keepends=True))
        if line.strip()
    ]
    if not records:
        raise ValueError("no assistant evidence events found")
    times = [record.timestamp for record in records]
    window_start = (min(times) - timedelta(seconds=1)).isoformat()
    window_end = (max(times) + timedelta(seconds=1)).isoformat()

    cases = LAB_CASES
    if trace_map is not None:
        cases = (*LAB_CASES, NORMAL_CASE)
        expected = {scenario for scenario, _, _ in cases}
        if (
            not isinstance(trace_map, dict) or set(trace_map) != expected
            or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value) for value in trace_map.values())
            or len(set(trace_map.values())) != len(expected)
        ):
            raise ValueError("invalid HTTP trace map")

    findings = []
    for scenario, source, reason in cases:
        request_id = trace_map[scenario] if trace_map is not None else scenario
        created = client.post(CREATE_ROUTE, json={"question": QUESTION})
        created.raise_for_status()
        pending = created.json()
        session_id = pending["session_id"]
        response = client.post(EVIDENCE_ROUTE.format(session_id=session_id), json={
            "request_id": request_id,
            "window_start": window_start,
            "window_end": window_end,
            "jsonl": raw_log,
            "log_format": "lab",
        })
        response.raise_for_status()
        data = response.json()
        finding, session = data["finding"], data["session"]
        result = session["result"]
        if (
            finding["request_id"] != request_id or finding["source"] != source or finding["reason"] != reason
            or any(row["request_id"] != request_id for row in finding["evidence"])
        ):
            raise RuntimeError(f"unexpected log evidence for {request_id}")
        if scenario == NORMAL_CASE[0]:
            has_success = any(
                row.request_id == request_id and row.event == "upstream_response" and row.status == 200
                for row in records
            )
            if not has_success or finding["status"] != "insufficient_evidence" or finding["evidence"] or session != pending:
                raise RuntimeError(f"healthy upstream response changed pending session {request_id}")
        elif source is None:
            if finding["status"] != "needs_clarification" or not finding["evidence"] or session != pending:
                raise RuntimeError(f"timeout changed pending session {request_id}")
        elif (
            finding["status"] != "confirmed" or result["status"] != "answered" or session["log_evidence"] != finding
            or not finding["evidence"]
            or not result["citations"] or any(not item.startswith(f"{source}@") for item in result["citations"])
        ):
            raise RuntimeError(f"missing confirmed answer or citation for {request_id}")
        saved = client.get(f"{CREATE_ROUTE}/{session_id}")
        saved.raise_for_status()
        if saved.json() != session:
            raise RuntimeError(f"saved session differs for {request_id}")
        findings.append({
            "scenario": scenario,
            "request_id": request_id,
            "status": result["status"],
            "finding_status": finding["status"],
            "reason": finding["reason"],
            "source": source,
            "lines": [row["line"] for row in finding["evidence"]],
            "citations": result["citations"],
        })
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description="用 Java 集成测试导出的日志验证 InferOps")
    parser.add_argument("--lab-log", type=Path, required=True)
    parser.add_argument("--trace-map", type=Path, help="HTTP 测试导出的场景与 Trace ID 映射")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    try:
        raw_log = args.lab_log.read_text(encoding="utf-8-sig")
        trace_map = json.loads(args.trace_map.read_text(encoding="utf-8-sig")) if args.trace_map is not None else None
        data_root = PROJECT / ".inferops"
        data_root.mkdir(exist_ok=True)
        with Ollama(args.ollama_url) as ollama, TemporaryDirectory(prefix="lab-demo-", dir=data_root) as scratch:
            app = build_local_app(ollama, Path(scratch))
            with temporary_server(app) as origin, httpx.Client(base_url=origin, timeout=60, trust_env=False) as client:
                findings = verify_lab_evidence(client, raw_log, trace_map)
    except (OSError, ValueError, RuntimeError, httpx.HTTPError) as exc:
        parser.error(str(exc))
    print(json.dumps({"status": "passed", "cases": findings}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
