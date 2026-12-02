from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
import logging
from pathlib import Path
import sqlite3
from threading import Barrier, Event
from time import sleep
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from inferops.api import create_app
from inferops.demo import run_demo
from inferops.evidence_qa import EvidenceModelBusy, limit_evidence_judge
from inferops.evidence_sessions import EvidenceSessions
from inferops.http_benchmark import run_http_load
from inferops.index import Chunk, Index
from inferops.ollama import ProviderError
from inferops.workflow import Diagnose


QUESTION = "模型服务返回 HTTP 429，要核对哪些限制？"
UPSTREAM = Chunk("upstream-429", "v1", 6, 8, "## 优先排查\n检查账户额度。", "upstream-429@v1:L6-8")
GATEWAY = Chunk("gateway-429", "v1", 13, 18, "## 优先排查本地网关\n检查限流规则。", "gateway-429@v1:L13-18")
LOG_FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "rate_limit_events.jsonl"


def log_submission(request_id):
    return {
        "request_id": request_id,
        "window_start": "2026-11-28T09:00:00Z",
        "window_end": "2026-11-28T09:01:00Z",
        "jsonl": LOG_FIXTURE.read_text(encoding="utf-8"),
    }


class FixtureEmbedding:
    identity = "example-embedding"

    def embed(self, texts):
        return [[1.0] for _ in texts]


def make_client(tmp_path, judge, *, readiness=None):
    index = Index(tmp_path / "index.sqlite", FixtureEmbedding())
    diagnose = Diagnose(tmp_path / "checkpoints.sqlite", index, generate=None)

    def search(question, document):
        assert QUESTION in question or document is None
        return [chunk for chunk in (UPSTREAM, GATEWAY) if document is None or chunk.document == document]

    sessions = EvidenceSessions(tmp_path / "evidence.sqlite", search, judge)
    return TestClient(create_app(diagnose, evidence_sessions=sessions, readiness=readiness))


def test_trace_workbench_serves_replayable_spring_boot_sample(tmp_path):
    with make_client(tmp_path, lambda _question, _eligible: {"selected": [1]}) as client:
        page = client.get("/trace/")
        assert page.status_code == 200
        assert page.headers["content-type"].startswith("text/html")
        sample = client.get("/trace/spring-boot-sample.json").json()
        pending = client.post("/evidence-sessions", json={"question": QUESTION}).json()
        path = f'/evidence-sessions/{pending["session_id"]}/log-evidence'
        response = client.post(path, json={
            "request_id": sample["traces"]["upstream"],
            "window_start": sample["window_start"],
            "window_end": sample["window_end"],
            "jsonl": sample["log"],
            "log_format": "lab",
        })
        assert response.status_code == 200
        result = response.json()
        assert result["finding"]["source"] == "upstream-429"
        assert [event["line"] for event in result["finding"]["evidence"]] == [2, 3]
        assert result["session"]["result"]["citations"] == ["upstream-429@v1:L6-8"]


def test_evidence_session_citation_resolves_only_the_issued_revision(tmp_path):
    corpus = tmp_path / "runbooks"
    corpus.mkdir()
    runbook = corpus / "upstream-429.md"
    passage = "## 优先排查\n核对账户额度。"
    document = f"# 上游限流\n\n{passage}\n".encode("utf-8")
    runbook.write_bytes(document)
    revision = sha256(document).hexdigest()
    index = Index(tmp_path / "index.sqlite", FixtureEmbedding())
    index.rebuild(corpus)
    diagnose = Diagnose(tmp_path / "checkpoints.sqlite", index, generate=None)
    sessions = EvidenceSessions(
        tmp_path / "evidence.sqlite",
        lambda question, source: index.search(question, document=source),
        lambda _question, _eligible: {"selected": [1]},
    )

    with TestClient(create_app(diagnose, evidence_sessions=sessions)) as client:
        pending = client.post("/evidence-sessions", json={"question": QUESTION}).json()
        path = f'/evidence-sessions/{pending["session_id"]}'
        reply = client.post(f"{path}/log-evidence", json=log_submission("upstream-001"))
        assert reply.status_code == 200
        citation_id = f"upstream-429@{revision[:12]}:L3-4"
        assert reply.json()["session"]["result"]["citations"] == [citation_id]

        cited = f"{path}/citations/{citation_id}"
        preview = client.get(cited)
        assert preview.status_code == 200
        assert preview.json() == {
            "citation_id": citation_id, "document": "upstream-429", "revision": revision,
            "start_line": 3, "end_line": 4, "text": passage,
        }
        unissued = client.get(f"{path}/citations/upstream-429@{revision[:12]}:L1-2")
        assert unissued.status_code == 404
        assert unissued.json()["detail"] == "citation not issued for this session"

        runbook.write_bytes(document.replace("账户额度".encode(), "更新后额度".encode()))
        index.rebuild(corpus)
        missing = client.get(cited)
        assert missing.status_code == 404
        assert missing.json()["detail"] == "citation revision not indexed"


def test_evidence_session_survives_restart_and_replays_confirmation(tmp_path):
    judged = []

    def judge(question, eligible):
        assert QUESTION in question
        assert eligible == [UPSTREAM]
        judged.append(question)
        return {"selected": [1]}

    with make_client(tmp_path, judge) as client:
        response = client.post("/evidence-sessions", json={"question": QUESTION})
        assert response.status_code == 201
        pending = response.json()
        assert pending["result"]["status"] == "needs_clarification"
        assert not judged
    path = f'/evidence-sessions/{pending["session_id"]}'

    with make_client(tmp_path, judge) as client:
        assert client.get(path).json() == pending
        confirmed = client.put(f"{path}/source", json={"source": "upstream-429"})
        assert confirmed.status_code == 200
        assert confirmed.json()["result"]["citations"] == [UPSTREAM.citation_id]

    with make_client(tmp_path, judge) as client:
        assert client.get(path).json() == confirmed.json()
        assert client.put(f"{path}/source", json={"source": "upstream-429"}).json() == confirmed.json()
        assert client.put(f"{path}/source", json={"source": "gateway-429"}).status_code == 409
        assert len(judged) == 1


def test_evidence_api_validates_inputs_and_rejects_confirmation_without_pending_question(tmp_path):
    with make_client(tmp_path, lambda *_: {"selected": []}) as client:
        assert client.post("/evidence-sessions", json={"question": " "}).status_code == 422
        assert client.get(f"/evidence-sessions/{uuid4().hex}").status_code == 404
        result = client.post("/evidence-sessions", json={"question": "显存不足怎么排查？"}).json()
        assert result["result"]["status"] == "insufficient_evidence"
        path = f'/evidence-sessions/{result["session_id"]}/source'
        assert client.put(path, json={"source": "unconfirmed"}).status_code == 422
        assert client.put(path, json={"source": "upstream-429"}).status_code == 409


def test_evidence_api_retains_pending_question_after_provider_failure(tmp_path):
    def unavailable(*_):
        raise ProviderError("timeout")

    with make_client(tmp_path, unavailable) as client:
        pending = client.post("/evidence-sessions", json={"question": QUESTION}).json()
        path = f'/evidence-sessions/{pending["session_id"]}'
        assert client.put(f"{path}/source", json={"source": "gateway-429"}).status_code == 503
        assert client.get(path).json() == pending

    with make_client(tmp_path, lambda *_: {"selected": [1]}) as client:
        answer = client.put(f"{path}/source", json={"source": "gateway-429"})
        assert answer.status_code == 200
        assert answer.json()["result"]["citations"] == [GATEWAY.citation_id]


def test_concurrent_confirmations_commit_at_most_one_source(tmp_path):
    both_entered = Barrier(2, timeout=5)

    def judge(*_):
        both_entered.wait()
        return {"selected": [1]}

    with make_client(tmp_path, judge) as client:
        pending = client.post("/evidence-sessions", json={"question": QUESTION}).json()
        path = f'/evidence-sessions/{pending["session_id"]}'
        with ThreadPoolExecutor(max_workers=2) as pool:
            requests = [
                pool.submit(client.put, f"{path}/source", json={"source": source})
                for source in ("upstream-429", "gateway-429")
            ]
            responses = [request.result() for request in requests]
        assert sorted(result.status_code for result in responses) == [200, 409]
        winner = next(result.json() for result in responses if result.status_code == 200)
        assert client.get(path).json() == winner


def test_model_capacity_rejects_overlap_and_allows_retry_on_same_session(tmp_path):
    entered = Event()
    release = Event()
    calls = []

    def judge(question, eligible):
        calls.append(question)
        entered.set()
        assert release.wait(timeout=5)
        if len(calls) == 2:
            raise ProviderError("timeout")
        return {"selected": [1]}

    with make_client(tmp_path, limit_evidence_judge(judge, max_concurrent=1)) as client:
        first, second = [
            client.post("/evidence-sessions", json={"question": QUESTION}).json()
            for _ in range(2)
        ]
        first_path = f'/evidence-sessions/{first["session_id"]}/log-evidence'
        second_path = f'/evidence-sessions/{second["session_id"]}'
        log = log_submission("upstream-001")

        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(client.post, first_path, json=log)
            try:
                assert entered.wait(timeout=5)
                busy = client.post(f"{second_path}/log-evidence", json=log)
                assert busy.status_code == 503
                assert busy.headers["Retry-After"] == "1"
                assert busy.json()["detail"]["code"] == "evidence_model_busy"
                assert client.get(second_path).json() == second
                assert len(calls) == 1
            finally:
                release.set()
            assert running.result(timeout=5).status_code == 200

        failed_retry = client.post(f"{second_path}/log-evidence", json=log)
        assert failed_retry.status_code == 503
        assert "Retry-After" not in failed_retry.headers
        assert client.get(second_path).json() == second

        retry = client.post(f"{second_path}/log-evidence", json=log)
        assert retry.status_code == 200
        assert retry.json()["session"]["session_id"] == second["session_id"]
        assert retry.json()["session"]["result"]["citations"] == [UPSTREAM.citation_id]
        assert len(calls) == 3


def test_log_confirmation_persists_answer_and_evidence(tmp_path):
    judged = []

    def judge(question, eligible):
        assert QUESTION in question
        assert eligible == [UPSTREAM]
        judged.append(question)
        return {"selected": [1]}

    with make_client(tmp_path, judge) as client:
        pending = client.post("/evidence-sessions", json={"question": QUESTION}).json()
        path = f'/evidence-sessions/{pending["session_id"]}'
        response = client.post(f"{path}/log-evidence", json=log_submission("upstream-001"))
        assert response.status_code == 200
        body = response.json()
        assert body["finding"]["status"] == "confirmed"
        assert [row["line"] for row in body["finding"]["evidence"]] == [4, 3]
        assert body["session"]["log_evidence"] == body["finding"]
        assert body["session"]["result"]["citations"] == [UPSTREAM.citation_id]

    with make_client(tmp_path, judge) as client:
        assert client.get(path).json() == body["session"]
        assert client.post(f"{path}/log-evidence", json=log_submission("upstream-001")).json() == body
        assert client.post(f"{path}/log-evidence", json=log_submission("gateway-001")).status_code == 409
        assert len(judged) == 1


def test_unconfirmed_and_invalid_logs_leave_session_pending(tmp_path):
    def judge(*_):
        raise AssertionError("unconfirmed logs must not call the model")

    with make_client(tmp_path, judge) as client:
        pending = client.post("/evidence-sessions", json={"question": QUESTION}).json()
        path = f'/evidence-sessions/{pending["session_id"]}'
        for request_id in ("client-001", "conflict-001"):
            body = client.post(f"{path}/log-evidence", json=log_submission(request_id)).json()
            assert body["finding"]["status"] == "needs_clarification"
            assert body["session"] == pending
        response = client.post(f"{path}/log-evidence", json={**log_submission("client-001"), "jsonl": "bad line"})
        assert response.status_code == 422
        assert response.json()["detail"] == "invalid log record at line 1"
        assert client.get(path).json() == pending


def test_log_evidence_available_to_legacy_pending_session(tmp_path):
    session_id = uuid4().hex
    result = '{"status":"needs_clarification","reason":"rate_limit_source_unconfirmed","answer":"请确认来源","citations":[],"candidate_ids":[]}'
    with closing(sqlite3.connect(tmp_path / "evidence.sqlite")) as conn, conn:
        conn.execute(
            "CREATE TABLE evidence_sessions (session_id TEXT PRIMARY KEY, pending_question TEXT, source TEXT, result TEXT NOT NULL)"
        )
        conn.execute("INSERT INTO evidence_sessions VALUES (?, ?, NULL, ?)", (session_id, QUESTION, result))

    with make_client(tmp_path, lambda *_: {"selected": [1]}) as client:
        path = f"/evidence-sessions/{session_id}"
        assert client.get(path).json()["log_evidence"] is None
        body = client.post(f"{path}/log-evidence", json=log_submission("gateway-001")).json()
        assert body["session"]["result"]["citations"] == [GATEWAY.citation_id]
        assert body["session"]["log_evidence"]["request_id"] == "gateway-001"


def test_http_load_excludes_warmup_and_reconciles_success_and_http_failure(tmp_path):
    calls = 0

    def judge(*_):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise ProviderError("timeout")
        return {"selected": [1]}

    with make_client(tmp_path, judge) as client:
        report = run_http_load(
            client, log_submission("upstream-001"), requests=3, concurrency=1, model_busy_retries=1,
        )
    assert calls == 4
    assert report["successful"] == 2 and report["failed"] == 1
    assert report["errors"] == {"log_evidence_http_503": 1}
    assert report["model_busy_cases"] == 0
    assert report["model_busy_retries"] == 0
    assert report["metric_counts_match"]
    assert report["observed_metric_delta"] == {
        "/evidence-sessions": {"201": 3},
        "/evidence-sessions/{session_id}/log-evidence": {"200": 2, "503": 1},
    }
    assert report["stage_counts_consistent"]
    assert {stage: values["samples"] for stage, values in report["stage_metrics"].items()} == {
        "log_analysis": 3, "retrieval": 3, "model_selection": 3, "sqlite_write": 2,
    }
    assert all(values["mean_ms"] >= 0 for values in report["stage_metrics"].values())


@pytest.mark.parametrize("recovers", [True, False])
def test_http_load_retries_model_busy_on_same_session_and_counts_attempts(tmp_path, monkeypatch, recovers):
    waits = []
    monkeypatch.setattr("inferops.http_benchmark.sleep", waits.append)
    calls = 0

    def judge(*_):
        nonlocal calls
        calls += 1
        if calls == 2 or (calls == 3 and not recovers):
            raise EvidenceModelBusy
        return {"selected": [1]}

    with make_client(tmp_path, judge) as client:
        post = client.post
        paths = []

        def record(path, **kwargs):
            paths.append(path)
            return post(path, **kwargs)

        monkeypatch.setattr(client, "post", record)
        report = run_http_load(
            client, log_submission("upstream-001"), requests=1, concurrency=1, model_busy_retries=1,
        )

    assert waits == [1]
    assert len(paths) == 5
    assert paths[0] == paths[2] == "/evidence-sessions"
    assert paths[3] == paths[4]
    assert paths[1] != paths[3]
    success_count = int(recovers)
    assert report["successful"] == success_count and report["failed"] == 1 - success_count
    assert report["model_busy_cases"] == 1
    assert report["model_busy_retries"] == 1
    assert report["recovered_cases"] == success_count
    assert report["log_submission_attempts"] == 2
    assert report["metric_counts_match"] and report["stage_counts_consistent"]
    assert report["observed_metric_delta"]["/evidence-sessions/{session_id}/log-evidence"] == (
        {"200": 1, "503": 1} if recovers else {"503": 2}
    )
    assert report["stage_metrics"]["model_selection"]["samples"] == 2
    assert report["stage_metrics"]["sqlite_write"]["samples"] == success_count


def test_http_load_flags_missing_stage_metrics_even_when_responses_succeed(tmp_path, monkeypatch):
    with make_client(tmp_path, lambda *_: {"selected": [1]}) as client:
        get = client.get

        def legacy_metrics(path):
            response = get(path)
            lines = response.text.splitlines()
            return httpx.Response(
                response.status_code, request=response.request,
                text="\n".join(line for line in lines if "inferops_log_evidence_stage_duration_seconds" not in line),
            )

        monkeypatch.setattr(client, "get", legacy_metrics)
        report = run_http_load(client, log_submission("upstream-001"), requests=1, concurrency=1)

    assert report["successful"] == 1
    assert report["metric_counts_match"]
    assert not report["stage_counts_consistent"]
    assert all(values == {"samples": 0, "mean_ms": None} for values in report["stage_metrics"].values())


@pytest.mark.parametrize("corrupt_client_reply", [False, True])
def test_mixed_http_load_checks_clarifications_and_stage_counts(tmp_path, monkeypatch, corrupt_client_reply):
    judged = []

    def judge(_question, candidates):
        judged.append(candidates[0].document)
        return {"selected": [1]}

    with make_client(tmp_path, judge) as client:
        post = client.post

        def send(path, **kwargs):
            response = post(path, **kwargs)
            if corrupt_client_reply and kwargs["json"].get("request_id") == "client-001":
                payload = response.json()
                payload["session"]["result"]["status"] = "answered"
                return httpx.Response(200, json=payload)
            return response

        monkeypatch.setattr(client, "post", send)
        report = run_http_load(
            client, log_submission("upstream-001"), requests=4, concurrency=2, workload="mixed",
        )

    expected_success = 3 if corrupt_client_reply else 4
    assert report["successful"] == expected_success
    assert report["metric_counts_match"] and report["stage_counts_consistent"]
    assert report["scenarios"]["client_only"]["successful"] == int(not corrupt_client_reply)
    assert report["scenarios"]["conflicting_logs"]["successful"] == 1
    assert report["scenarios"]["gateway"]["successful"] == report["scenarios"]["upstream"]["successful"] == 1
    assert report["stage_metrics"]["log_analysis"]["samples"] == 4
    assert report["stage_metrics"]["model_selection"]["samples"] == 2
    assert judged.count("upstream-429") == 2
    assert judged.count("gateway-429") == 1


def test_demo_shows_citations_preserves_conflict_and_reconciles_metrics(tmp_path):
    with make_client(
        tmp_path, lambda *_: {"selected": [1]}, readiness=lambda: {"ollama": "ok"},
    ) as client:
        report = run_demo(client, log_submission("upstream-001"))

    assert report["status"] == "passed"
    assert report["confirmed"]["status"] == "answered"
    assert report["confirmed"]["citations"] == [UPSTREAM.citation_id]
    assert report["confirmed"]["log_lines"] == [4, 3]
    assert report["conflict"]["status"] == "needs_clarification"
    assert report["conflict"]["reason"] == "conflicting_dispatch_evidence"
    assert report["conflict"]["log_lines"] == [7, 8]
    assert report["benchmark"]["successful"] == report["benchmark"]["cases"] == 8
    assert report["benchmark"]["metric_counts_match"]
    assert report["benchmark"]["stage_counts_consistent"]
    assert report["slowest_stage"]["mean_ms"] >= 0


def test_lab_application_logs_complete_an_http_evidence_session(tmp_path):
    raw_log = (
        'INFO other.logger - startup\n'
        'inferops.assistant - INFEROPS_AI_EVENT {"timestamp":"2026-11-28T09:00:06Z",'
        '"traceId":"lab-upstream-001","event":"upstream_dispatched"}\n'
        'inferops.assistant - INFEROPS_AI_EVENT {"timestamp":"2026-11-28T09:00:07Z",'
        '"traceId":"lab-upstream-001","event":"upstream_response","status":429}\n'
    )
    with make_client(tmp_path, lambda *_: {"selected": [1]}) as client:
        pending = client.post("/evidence-sessions", json={"question": QUESTION}).json()
        response = client.post(
            f'/evidence-sessions/{pending["session_id"]}/log-evidence',
            json={**log_submission("lab-upstream-001"), "jsonl": raw_log, "log_format": "lab"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["session"]["result"]["citations"] == [UPSTREAM.citation_id]
        assert [row["line"] for row in body["finding"]["evidence"]] == [2, 3]


def test_log_stage_metrics_attribute_injected_delay_and_skip_replay(tmp_path, caplog):
    model_delay = 0.06

    def judge(*_):
        sleep(model_delay)
        return {"selected": [1]}

    with caplog.at_level(logging.INFO, logger="uvicorn.error.inferops"):
        with make_client(tmp_path, judge) as client:
            pending = client.post("/evidence-sessions", json={"question": QUESTION}).json()
            session_id = pending["session_id"]
            path = f"/evidence-sessions/{session_id}/log-evidence"
            for _ in range(2):
                assert client.post(path, json=log_submission("upstream-001")).status_code == 200
            metrics = client.get("/metrics").text

    assert session_id not in metrics
    stage_samples = {
        (sample.name, sample.labels.get("stage")): sample.value
        for family in text_string_to_metric_families(metrics)
        for sample in family.samples
        if sample.name.startswith("inferops_log_evidence_stage_duration_seconds_")
    }
    name = "inferops_log_evidence_stage_duration_seconds"
    assert stage_samples[f"{name}_sum", "model_selection"] >= model_delay
    assert stage_samples[f"{name}_count", "model_selection"] == 1
    assert stage_samples[f"{name}_count", "retrieval"] == 1
    assert stage_samples[f"{name}_count", "sqlite_write"] == 1
    assert stage_samples[f"{name}_count", "log_analysis"] == 2

    records = [json.loads(record.getMessage()) for record in caplog.records if record.name == "uvicorn.error.inferops"]
    assert len(records) == 2
    assert all(record["session_id"] == session_id for record in records)
    assert set(records[0]["stage_ms"]) == {"log_analysis", "retrieval", "model_selection", "sqlite_write"}
    assert set(records[1]["stage_ms"]) == {"log_analysis"}
