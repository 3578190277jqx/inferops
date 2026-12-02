from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from inferops.incident import Incident
from inferops.index import Index


def evaluate(index: Index, labels: Path) -> dict:
    cases = [json.loads(line) for line in labels.read_text(encoding="utf-8").splitlines() if line.strip()]
    reports = {}
    for mode in ("lexical", "dense", "hybrid"):
        results = []
        for case in cases:
            hits = index.search(case["query"], mode=mode)
            expected = set(case["documents"])
            actual = {item.document for item in hits}
            results.append({
                **case, "recall_at_5": len(expected & actual) / len(expected) if expected else None,
                "empty": not hits, "hits": [asdict(item) for item in hits],
            })
        answerable = [r for r in results if r["recall_at_5"] is not None]
        unanswerable = [r for r in results if r["recall_at_5"] is None]
        reports[mode] = {
            "cases": len(cases),
            "answerable": len(answerable),
            "unanswerable": len(unanswerable),
            "recall_at_5": sum(r["recall_at_5"] for r in answerable) / len(answerable) if answerable else None,
            "unanswerable_empty": sum(r["empty"] for r in unanswerable),
            "results": results,
        }
    return reports


def from_benchmark(report: dict) -> Incident:
    qualified = [
        row for row in report["rows"] if row["ok"]
        and row["queue_ms"] + row["ttft_ms"] >= 300
        and row["queue_ms"] >= row["ttft_ms"]
    ]
    if not qualified:
        raise ValueError("no measured request had queue wait >= 50% of end-to-end TTFT and TTFT >= 300 ms")
    row = max(qualified, key=lambda r: r["queue_ms"])
    observed = datetime.fromisoformat(row["completed_at"])
    source = f"benchmark:request-{row['request']}"
    return Incident(
        title="本机压测中观测到入口排队",
        service="ollama-local",
        window_start=observed - timedelta(seconds=1),
        window_end=observed + timedelta(seconds=1),
        observations=[
            {"kind": kind, "value": value, "timestamp": observed, "source": source, "provenance": "measured"}
            for kind, value in (("queue_ms", row["queue_ms"]), ("ttft_ms", row["queue_ms"] + row["ttft_ms"]))
        ],
    )
