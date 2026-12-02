from functools import partial

import httpx
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from inferops.api import create_app
from inferops.index import Index
from inferops.monitoring import check_ollama_readiness
from inferops.ollama import Ollama, OllamaEmbedding
from inferops.workflow import Diagnose


def make_app(tmp_path, server):
    index = Index(tmp_path / "index.sqlite", OllamaEmbedding(server, "bge-m3:latest"))
    diagnose = Diagnose(tmp_path / "checkpoints.sqlite", index, generate=None)
    return create_app(diagnose, readiness=partial(
        check_ollama_readiness, server, embedding_model="bge-m3:latest", answer_model="qwen2.5:7b",
    ))


def test_readiness_reports_installed_models_and_ollama_failure_independently(tmp_path):
    catalog = [{"name": "bge-m3:latest"}, {"model": "qwen2.5:7b"}]
    offline = False

    def tags(request):
        assert request.url.path == "/api/tags"
        assert request.extensions["timeout"]["read"] == 2
        if offline:
            raise httpx.ConnectError("offline", request=request)
        return httpx.Response(200, json={"models": catalog})

    with Ollama("http://127.0.0.1:11434", transport=httpx.MockTransport(tags)) as server:
        with TestClient(make_app(tmp_path, server)) as client:
            assert client.get("/ready").json() == {
                "status": "ready", "checks": {"ollama": "ok", "embedding_model": "ok", "answer_model": "ok"},
            }
            catalog.pop()
            missing = client.get("/ready")
            assert missing.status_code == 503
            assert missing.json()["checks"]["answer_model"] == "missing"

            offline = True
            outage = client.get("/ready")
            assert outage.status_code == 503
            assert outage.json()["checks"]["ollama"] == "unavailable"
            assert client.get("/health").json() == {"status": "up", "scope": "application"}


def test_prometheus_metrics_group_requests_by_route_template(tmp_path):
    with Ollama("http://127.0.0.1:11434") as server:
        with TestClient(make_app(tmp_path, server)) as client:
            assert client.get("/diagnoses/run-a").status_code == 404
            assert client.get("/diagnoses/run-b").status_code == 404
            assert client.get("/nonexistent/a").status_code == 404
            client.get("/health")
            response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "run-a" not in response.text and "run-b" not in response.text
    samples = {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
    }
    diagnosis = (("method", "GET"), ("route", "/diagnoses/{run_id}"), ("status", "404"))
    unmatched = (("method", "GET"), ("route", "unmatched"), ("status", "404"))
    assert samples["inferops_http_requests_total", diagnosis] == 2
    assert samples["inferops_http_requests_total", unmatched] == 1
    assert samples["inferops_http_request_duration_seconds_count", diagnosis] == 2
    assert all(dict(labels).get("route") not in {"/metrics", "/health"} for _, labels in samples)
