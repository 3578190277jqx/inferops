from pathlib import Path

import pytest

from inferops.log_evidence import LogScope, analyze_rate_limit, normalize_lab_logs


FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "rate_limit_events.jsonl"


def scope(request_id):
    return LogScope(
        request_id=request_id,
        window_start="2026-11-28T09:00:00Z",
        window_end="2026-11-28T09:01:00Z",
    )


@pytest.mark.parametrize(("request_id", "status", "source", "lines"), [
    ("gateway-001", "confirmed", "gateway-429", [1]),
    ("upstream-001", "confirmed", "upstream-429", [4, 3]),
    ("client-001", "needs_clarification", None, [6]),
    ("conflict-001", "needs_clarification", None, [7, 8]),
    ("orphan-001", "needs_clarification", None, [10]),
    ("unseen-001", "insufficient_evidence", None, []),
])
def test_rate_limit_requires_a_coherent_request_trace(request_id, status, source, lines):
    with FIXTURE.open(encoding="utf-8") as logs:
        result = analyze_rate_limit(logs, scope(request_id))
    assert (result.status, result.source) == (status, source)
    assert [event.line for event in result.evidence] == lines
    assert all(event.request_id == request_id for event in result.evidence)


def test_malformed_line_reports_its_physical_number():
    malformed = '{"timestamp":"2026-11-28T09:00:06Z","request_id":"client-001","event":"client_response","status":"429"}'
    with pytest.raises(ValueError, match="line 2"):
        analyze_rate_limit(["\n", malformed], scope("client-001"))


def test_lab_log_adapter_preserves_source_lines_and_whitelists_fields():
    logs = [
        "INFO other.logger - unrelated output\n",
        '2026-11-28 09:00:00 INFO [traceId=lab-1] [main] inferops.assistant - INFEROPS_AI_EVENT '
        '{"timestamp":"2026-11-28T09:00:07Z","traceId":"lab-1","event":"upstream_timeout","prompt":"private"}\n',
        'inferops.assistant - INFEROPS_AI_EVENT {"timestamp":"2026-11-28T09:00:06Z",'
        '"traceId":"lab-1","event":"upstream_dispatched"}\n',
        'inferops.assistant - INFEROPS_AI_EVENT {"timestamp":"2026-11-28T09:00:07Z",'
        '"traceId":"different","event":"upstream_response","status":429}\n',
    ]
    normalized = list(normalize_lab_logs(logs))
    assert len(normalized) == 4 and normalized[0].strip() == ""
    assert "private" not in normalized[1] and "prompt" not in normalized[1]
    result = analyze_rate_limit(normalized, scope("lab-1"))
    assert result.status == "needs_clarification" and result.source is None
    assert result.reason == "upstream_timeout_without_429"
    assert [item.line for item in result.evidence] == [3, 2]
