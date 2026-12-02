import argparse
from ipaddress import ip_address
import json
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from inferops.http_benchmark import run_http_load


def local_api_url(value: str) -> str:
    url = urlsplit(value)
    host = url.hostname or ""
    try:
        loopback = host == "localhost" or ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if (
        not loopback or url.scheme != "http" or url.path not in ("", "/")
        or url.username is not None or url.query or url.fragment
    ):
        raise argparse.ArgumentTypeError("use a loopback HTTP origin such as http://127.0.0.1:8765")
    return value.rstrip("/")


def main() -> int:
    parser = argparse.ArgumentParser(description="复测本地 HTTP 日志续答与 Prometheus 计数")
    parser.add_argument("--api-url", default="http://127.0.0.1:8765", type=local_api_url)
    parser.add_argument("--requests", type=int, default=8, help="正式用例数，另执行一次预热")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--workload", choices=("upstream", "mixed"), default="upstream")
    parser.add_argument("--model-busy-retries", type=int, default=0, help="模型过载时最多重试几次（0–3）")
    args = parser.parse_args()

    fixture = Path(__file__).resolve().parents[1] / "examples" / "rate_limit_events.jsonl"
    try:
        submission = {
            "request_id": "upstream-001",
            "window_start": "2026-11-28T09:00:00Z",
            "window_end": "2026-11-28T09:01:00Z",
            "jsonl": fixture.read_text(encoding="utf-8"),
        }
        with httpx.Client(base_url=args.api_url, timeout=60, trust_env=False) as client:
            report = run_http_load(
                client, submission, requests=args.requests, concurrency=args.concurrency,
                model_busy_retries=args.model_busy_retries, workload=args.workload,
            )
    except (OSError, ValueError, RuntimeError, httpx.HTTPError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["failed"] == 0 and report["metric_counts_match"] and report["stage_counts_consistent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
