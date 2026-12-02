from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import math
import shutil
from statistics import median
import subprocess
from threading import BoundedSemaphore, Event, Thread
from time import perf_counter

from inferops.ollama import Ollama, ProviderError


PROMPT = (
    "In English, explain what first-token latency, queue wait, and decode throughput tell "
    "an inference operator. Give a one-sentence explanation of each and one concrete measurement example."
)


def p95(values: Iterable[float]) -> float | None:
    ordered = sorted(values)
    return round(ordered[math.ceil(0.95 * len(ordered)) - 1], 2) if ordered else None


def summarize(rows: list[dict], seconds: float) -> dict:
    good = [row for row in rows if row["ok"]]
    failed = Counter(row["error"] for row in rows if not row["ok"])

    return {
        "requests": len(rows), "successful": len(good), "failed": len(rows) - len(good),
        "errors": dict(failed),
        "total_wall_seconds": round(seconds, 3),
        "queue_p95_ms": p95([row["queue_ms"] for row in rows]),
        "ttft_p95_ms": p95([row["ttft_ms"] for row in good]),
        "ttft_p50_ms": round(median(row["ttft_ms"] for row in good), 2) if good else None,
        "total_latency_p95_ms": p95([row["total_ms"] for row in good]),
        "end_to_end_ttft_p95_ms": p95([row["ttft_ms"] + row["queue_ms"] for row in good]),
        "output_tokens_per_second": round(sum(row["output_tokens"] for row in good) / seconds, 2),
    }


def gpu_memory() -> int | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return int(proc.stdout.splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def benchmark(
    server: Ollama, model: str, requests: int, concurrency: int, admission_slots: int, output_limit: int,
) -> dict:
    if not 1 <= admission_slots <= concurrency <= requests <= 32 or concurrency > 4 or not 8 <= output_limit <= 128:
        raise ValueError("expected 1 <= slots <= concurrency <= requests <= 32, concurrency <= 4, output 8–128")
    identity = server.identity(model)
    gate = BoundedSemaphore(admission_slots)
    stop = Event()
    samples: list[int] = []

    def sample():
        while not stop.is_set():
            value = gpu_memory()
            if value is not None:
                samples.append(value)
            stop.wait(0.35)

    def request(sequence: int) -> dict:
        queued = perf_counter()
        with gate:
            result = {
                "request": sequence,
                "queue_ms": round((perf_counter() - queued) * 1000, 2),
            }
            try:
                g = server.generate(model, PROMPT, output_limit=output_limit)
                result.update(
                    ok=True, ttft_ms=round(g.ttft_ms, 2), total_ms=round(g.total_ms, 2),
                    load_ms=round(g.load_ms, 2), input_tokens=g.input_tokens, output_tokens=g.output_tokens,
                )
            except ProviderError as exc:
                result.update(ok=False, error=exc.code)
            result["completed_at"] = datetime.now(timezone.utc).isoformat()
            return result

    baseline = gpu_memory()
    sampler = Thread(target=sample, daemon=True)
    sampler.start()
    started = perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(request, range(1, requests + 1)))
        seconds = perf_counter() - started
    finally:
        stop.set()
        sampler.join()
    return {
        "provenance": "measured",
        "model": identity,
        "concurrency": concurrency,
        "admission_slots": admission_slots,
        "max_output_tokens": output_limit,
        "queue_scope": "benchmark admission semaphore",
        "ttft_scope": "HTTP send to first non-empty streamed response",
        "prompt": PROMPT,
        "gpu_used_mib_before": baseline,
        "gpu_used_mib_peak_sampled": max(samples) if samples else None,
        "summary": summarize(results, seconds),
        "rows": results,
    }
