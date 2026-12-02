from dataclasses import asdict

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from inferops.api import create_app
from inferops.incident import Incident, assess
from inferops.index import Index
from inferops.ollama import ProviderError
from inferops.workflow import Diagnose


def case(*observations):
    return Incident.model_validate({
        "title": "推理队列请求积压",
        "service": "ollama-local",
        "window_start": "2026-11-25T09:00:00Z",
        "window_end": "2026-11-25T09:01:00Z",
        "observations": list(observations),
    })


def observation(kind, value, at="2026-11-25T09:00:05Z"):
    return {"kind": kind, "value": value, "timestamp": at, "source": "fixture", "provenance": "simulated"}


class FixedEmbedding:
    identity = "test-small"

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


def diagnose(tmp_path, generate):
    docs = tmp_path / "corpus"
    docs.mkdir()
    (docs / "queue-delay.md").write_text("# 排队\n推理队列。检验 admission queue 和 TTFT。", encoding="utf8")
    (docs / "upstream-429.md").write_text(
        "# 上游 429 限流\n检查上游额度、请求频率和并发限制，遵守 Retry-After。", encoding="utf8"
    )
    index = Index(tmp_path / "cache.sqlite", FixedEmbedding())
    index.rebuild(docs)
    return Diagnose(tmp_path / "checkpoints.sqlite", index, generate)


def test_rejects_malformed_measurement_and_bad_window():
    with pytest.raises(ValidationError):
        case(observation("queue_ms", -30))
    with pytest.raises(ValidationError):
        case(observation("ttft_ms", "bad timestamp?", at="2026-11-25T09:00:00"))


def test_queue_diagnosis_needs_queue_and_ttft_inside_window():
    short = case(observation("ttft_ms", 500))
    assert assess(short).cause == "high_latency_unknown_cause"
    outside = case(observation("ttft_ms", 500), observation("queue_ms", 400, at="2026-11-25T10:00:00Z"))
    assert assess(outside).cause == "high_latency_unknown_cause"
    both = case(observation("ttft_ms", 900), observation("queue_ms", 700))
    result = assess(both)
    assert result.cause == "queue_delay"
    assert len(result.evidence_ids) == 2
    low = case(observation("ttft_ms", 200), observation("queue_ms", 700))
    assert assess(low).cause == "insufficient_evidence"


def test_api_preserves_429_diagnosis_and_replays_without_provider(tmp_path):
    def rate_limited(payload):
        raise ProviderError("http_429")

    service = diagnose(tmp_path, rate_limited)
    req = case(observation("http_status", 429))
    client = TestClient(create_app(service))
    result = client.post("/diagnoses", json=req.model_dump(mode="json"))
    assert result.status_code == 201
    state = result.json()
    assert state["mode"] == "rules"
    assert state["provider_error"] == "http_429"
    assert state["finding"]["cause"] == "upstream_rate_limited"
    assert state["finding"]["evidence_ids"] == ["OBS-1"]
    assert any(citation.startswith("upstream-429@") for citation in state["citations"])
    assert not any(citation.startswith("queue-delay@") for citation in state["citations"])
    assert client.get(f'/diagnoses/{state["run_id"]}').json() == state
    assert client.get("/diagnoses/unknown").status_code == 404


def test_unverifiable_model_citation_forces_fallback(tmp_path):
    service = diagnose(tmp_path, lambda _: {"summary": "不可信结果", "citations": ["unavailable-id"]})
    report = service.run(case(observation("ttft_ms", 900), observation("queue_ms", 700)))
    assert report["mode"] == "rules"
    assert report["provider_error"] == "invalid_citations"
    assert "不可信结果" not in report["summary"]


def test_measured_queue_incident_cites_queue_runbook_without_429_runbook(tmp_path):
    def offline(_):
        raise ProviderError("unreachable")

    service = diagnose(tmp_path, offline)
    report = service.run(
        case(
            {**observation("ttft_ms", 900), "provenance": "measured"},
            {**observation("queue_ms", 700), "provenance": "measured"},
        )
    )
    assert "OBS-1" in report["citations"]
    assert "OBS-2" in report["citations"]
    assert any(citation.startswith("queue-delay@") for citation in report["citations"])
    assert not any(citation.startswith("upstream-429@") for citation in report["citations"])
    assert any(ref["document"] == "upstream-429" for ref in report["references"])
    assert service.replay(report["run_id"]) == report


def test_queue_summary_only_sends_matching_runbook_to_generator(tmp_path):
    def generate(payload):
        assert {ref["document"] for ref in payload["references"]} == {"queue-delay"}
        return {
            "summary": "入口排队占主要时间。",
            "citations": [
                *(row["id"] for row in payload["evidence"]),
                payload["references"][0]["citation_id"],
            ],
        }

    service = diagnose(tmp_path, generate)
    report = service.run(case(observation("ttft_ms", 900), observation("queue_ms", 700)))
    assert report["mode"] == "ollama"
    assert report["summary"] == "入口排队占主要时间。"
