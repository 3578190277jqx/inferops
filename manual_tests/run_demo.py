import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter, sleep

from fastapi import FastAPI
import httpx
import uvicorn

from inferops.demo import run_demo
from inferops.monitoring import check_ollama_readiness
from inferops.ollama import Ollama
from inferops.server import ANSWER_MODEL, EMBEDDING_MODEL, PROJECT, build_local_app


@contextmanager
def temporary_server(app: FastAPI) -> Iterator[str]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        config = uvicorn.Config(app, log_level="warning", access_log=False, timeout_graceful_shutdown=5)
        server = uvicorn.Server(config)
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = perf_counter() + 5
            while not server.started and thread.is_alive() and perf_counter() < deadline:
                sleep(0.025)
            if not server.started:
                raise RuntimeError("temporary InferOps HTTP server failed to start")
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            if thread.is_alive():
                raise RuntimeError("temporary InferOps HTTP server did not shut down")


def main() -> int:
    parser = argparse.ArgumentParser(description="运行 InferOps 本机面试演示")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    try:
        log = {
            "request_id": "upstream-001",
            "window_start": "2026-11-28T09:00:00Z",
            "window_end": "2026-11-28T09:01:00Z",
            "jsonl": (PROJECT / "examples" / "rate_limit_events.jsonl").read_text(encoding="utf-8"),
        }
        data_root = PROJECT / ".inferops"
        data_root.mkdir(exist_ok=True)
        with Ollama(args.ollama_url) as ollama, TemporaryDirectory(prefix="interview-demo-", dir=data_root) as scratch:
            checks = check_ollama_readiness(ollama, embedding_model=EMBEDDING_MODEL, answer_model=ANSWER_MODEL)
            if any(status != "ok" for status in checks.values()):
                raise RuntimeError(f"Ollama readiness failed: {json.dumps(checks)}")
            app = build_local_app(ollama, Path(scratch))
            with temporary_server(app) as origin, httpx.Client(base_url=origin, timeout=60, trust_env=False) as client:
                report = run_demo(client, log)
            report["demo_origin"] = origin
    except (OSError, ValueError, RuntimeError, httpx.HTTPError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
