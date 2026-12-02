import json

import httpx
import pytest

from inferops.benchmark import summarize
from inferops.ollama import Ollama, ProviderError


def test_disallows_a_target_outside_the_loopback():
    with pytest.raises(ValueError, match="loopback"):
        Ollama("http://192.0.2.10:11434")


def test_stream_uses_content_event_and_ollama_token_counts():
    payload = [
        {"response": "", "done": False},
        {"response": "ok", "done": False},
        {"response": "", "done": True, "eval_count": 2, "prompt_eval_count": 6, "load_duration": 1000000},
    ]
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, text="\n".join(json.dumps(row) for row in payload))
    )
    with Ollama("http://127.0.0.1:11434", transport=transport) as client:
        r = client.generate("qwen:test", "synthetic input")
    assert r.text == "ok"
    assert r.output_tokens == 2 and r.input_tokens == 6 and r.load_ms == 1
    assert 0 <= r.ttft_ms <= r.total_ms


def test_truncated_stream_is_not_a_success():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, text='{"response":"half","done":false}\n')
    )
    with Ollama("http://127.0.0.1:11434", transport=transport) as client:
        with pytest.raises(ProviderError, match="incomplete") as error:
            client.generate("qwen:test", "synthetic input")
    assert error.value.code == "incomplete"


def test_429_carries_a_stable_reason_without_response_body():
    transport = httpx.MockTransport(lambda request: httpx.Response(429, text="private detail"))
    with Ollama("http://127.0.0.1:11434", transport=transport) as client:
        with pytest.raises(ProviderError) as error:
            client.generate("qwen:test", "synthetic input")
    assert error.value.code == "http_429"
    assert "private detail" not in str(error.value)


def test_benchmark_summary_keeps_failures_in_denominator():
    rows = [
        {"ok": True, "ttft_ms": 20, "total_ms": 50, "queue_ms": 5, "output_tokens": 12},
        {"ok": True, "ttft_ms": 50, "total_ms": 80, "queue_ms": 15, "output_tokens": 8},
        {"ok": False, "error": "http_429", "queue_ms": 2},
    ]
    result = summarize(rows, 2.0)
    assert result["requests"] == 3 and result["failed"] == 1
    assert result["ttft_p95_ms"] == 50
    assert result["output_tokens_per_second"] == 10
    assert result["errors"] == {"http_429": 1}
