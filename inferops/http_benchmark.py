from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import isfinite
from statistics import median
from time import perf_counter, sleep
from typing import Literal, get_args
from uuid import UUID

import httpx
from prometheus_client.parser import text_string_to_metric_families

from inferops.benchmark import p95
from inferops.evidence_qa import ConfirmedRateLimitSource
from inferops.timing import STAGE_DURATION_METRIC, Stage


CREATE_ROUTE = "/evidence-sessions"
EVIDENCE_ROUTE = "/evidence-sessions/{session_id}/log-evidence"
QUESTION = "模型服务返回 HTTP 429，要核对哪些限制？"
STAGES = get_args(Stage)
STAGE_COUNT = f"{STAGE_DURATION_METRIC}_count"
STAGE_SUM = f"{STAGE_DURATION_METRIC}_sum"
MAX_BUSY_RETRIES = 3
MAX_RETRY_AFTER_SECONDS = 5


@dataclass(frozen=True)
class LoadScenario:
    name: str
    request_id: str
    source: ConfirmedRateLimitSource | None
    reason: str


UPSTREAM = LoadScenario("upstream", "upstream-001", "upstream-429", "dispatched_then_upstream_429")
MIXED_SCENARIOS = (
    UPSTREAM,
    LoadScenario("gateway", "gateway-001", "gateway-429", "gateway_rejected_before_dispatch"),
    LoadScenario("client_only", "client-001", None, "client_429_only"),
    LoadScenario("conflicting_logs", "conflict-001", None, "conflicting_dispatch_evidence"),
)


@dataclass(frozen=True)
class CaseOutcome:
    elapsed_ms: float
    statuses: tuple[tuple[str, str], ...]
    scenario: str
    error: str | None = None
    log_attempts: int = 0
    busy_responses: int = 0
    busy_retries: int = 0


@dataclass(frozen=True)
class MetricsSnapshot:
    requests: dict[tuple[str, str], int]
    stages: dict[tuple[str, str], float]


def is_model_busy(response: httpx.Response) -> bool:
    if response.status_code != 503:
        return False
    try:
        payload = response.json()
    except ValueError:
        return False
    detail = payload.get("detail") if isinstance(payload, dict) else None
    return isinstance(detail, dict) and detail.get("code") == "evidence_model_busy"


def retry_after_seconds(response: httpx.Response) -> int | None:
    value = response.headers.get("Retry-After", "").strip()
    if not (value.isascii() and value.isdecimal() and len(value) <= 2):
        return None
    seconds = int(value)
    return seconds if seconds <= MAX_RETRY_AFTER_SECONDS else None


def matches_result(payload: dict, pending: dict, request_id: str, scenario: LoadScenario) -> bool:
    session, finding = payload["session"], payload["finding"]
    expected_status = "confirmed" if scenario.source is not None else "needs_clarification"
    if (
        finding["status"] != expected_status or finding["source"] != scenario.source
        or finding["reason"] != scenario.reason or finding["request_id"] != request_id
        or not finding["evidence"] or any(row["request_id"] != request_id for row in finding["evidence"])
    ):
        return False
    if scenario.source is None:
        return session == pending

    result = session["result"]
    return (
        session["session_id"] == pending["session_id"] and session["source"] == scenario.source
        and session["log_evidence"] == finding and result["status"] == "answered" and bool(result["citations"])
        and all(citation.startswith(f"{scenario.source}@") for citation in result["citations"])
    )


def exercise_log_answer(
    client: httpx.Client, submission: dict, *, model_busy_retries: int = 0, scenario: LoadScenario = UPSTREAM,
) -> CaseOutcome:
    started = perf_counter()
    statuses: list[tuple[str, str]] = []
    log_attempts = 0
    busy_responses = 0
    busy_retries = 0

    def finish(error: str | None = None) -> CaseOutcome:
        return CaseOutcome(
            (perf_counter() - started) * 1000,
            tuple(statuses),
            scenario=scenario.name,
            error=error,
            log_attempts=log_attempts,
            busy_responses=busy_responses,
            busy_retries=busy_retries,
        )

    stage = "create_session"
    try:
        response = client.post(CREATE_ROUTE, json={"question": QUESTION})
        statuses.append((CREATE_ROUTE, str(response.status_code)))
        if response.status_code != 201:
            return finish(f"{stage}_http_{response.status_code}")
        pending = response.json()
        if pending["result"]["status"] != "needs_clarification":
            return finish(f"{stage}_unexpected_result")
        session_id = UUID(pending["session_id"]).hex

        stage = "log_evidence"
        path = EVIDENCE_ROUTE.format(session_id=session_id)
        while True:
            log_attempts += 1
            response = client.post(path, json=submission)
            statuses.append((EVIDENCE_ROUTE, str(response.status_code)))
            if not is_model_busy(response):
                break
            busy_responses += 1
            if busy_retries >= model_busy_retries:
                break
            seconds = retry_after_seconds(response)
            if seconds is None:
                break
            sleep(seconds)
            busy_retries += 1
        if response.status_code != 200:
            return finish(f"{stage}_http_{response.status_code}")
        if not matches_result(response.json(), pending, submission["request_id"], scenario):
            return finish(f"{stage}_unexpected_result")
    except httpx.TimeoutException:
        return finish(f"{stage}_timeout")
    except httpx.TransportError:
        return finish(f"{stage}_transport_error")
    except (AttributeError, KeyError, TypeError, ValueError):
        return finish(f"{stage}_invalid_response")
    return finish()


def read_metrics(client: httpx.Client) -> MetricsSnapshot:
    response = client.get("/metrics")
    response.raise_for_status()
    requests = {}
    stages = {}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            route = sample.labels.get("route")
            stage = sample.labels.get("stage")
            if (
                sample.name == "inferops_http_requests_total" and sample.labels.get("method") == "POST"
                and route in (CREATE_ROUTE, EVIDENCE_ROUTE)
            ):
                requests[route, sample.labels["status"]] = int(sample.value)
            elif sample.name in (STAGE_COUNT, STAGE_SUM) and stage in STAGES:
                stages[stage, sample.name] = sample.value
    return MetricsSnapshot(requests, stages)


def summarize_stage_delta(
    before: MetricsSnapshot, after: MetricsSnapshot, *,
    analyzed: tuple[int, int], model_path: tuple[int, int],
) -> tuple[dict[str, dict[str, int | float | None]], bool]:
    result = {}
    consistent = True
    for stage in STAGES:
        count_key = (stage, STAGE_COUNT)
        sum_key = (stage, STAGE_SUM)
        if any(key not in snapshot.stages for snapshot in (before, after) for key in (count_key, sum_key)):
            result[stage] = {"samples": 0, "mean_ms": None}
            consistent = False
            continue

        count = after.stages[count_key] - before.stages[count_key]
        seconds = after.stages[sum_key] - before.stages[sum_key]
        minimum, maximum = analyzed if stage == "log_analysis" else model_path
        valid = count.is_integer() and minimum <= count <= maximum and isfinite(seconds) and seconds >= 0
        if count == 0 and seconds != 0:
            valid = False
        result[stage] = {
            "samples": int(count) if count.is_integer() else None,
            "mean_ms": round(seconds * 1000 / count, 2) if valid and count else None,
        }
        consistent = consistent and valid
    return result, consistent


def counts_by_route(counts: dict[tuple[str, str], int]) -> dict[str, dict[str, int]]:
    return {
        route: {status: count for (path, status), count in sorted(counts.items()) if path == route and count}
        for route in (CREATE_ROUTE, EVIDENCE_ROUTE)
    }


def run_http_load(
    client: httpx.Client, submission: dict, *, requests: int, concurrency: int, model_busy_retries: int = 0,
    workload: Literal["upstream", "mixed"] = "upstream",
) -> dict:
    if not 1 <= concurrency <= min(requests, 4) or not 1 <= requests <= 32:
        raise ValueError("expected 1–32 cases and concurrency between 1 and min(cases, 4)")
    if not 0 <= model_busy_retries <= MAX_BUSY_RETRIES:
        raise ValueError(f"model busy retries must be between 0 and {MAX_BUSY_RETRIES}")
    if workload not in {"upstream", "mixed"}:
        raise ValueError("workload must be upstream or mixed")

    scenarios = MIXED_SCENARIOS if workload == "mixed" else (UPSTREAM,)
    warmup_submission = {**submission, "request_id": UPSTREAM.request_id} if workload == "mixed" else submission
    warmup = exercise_log_answer(client, warmup_submission)
    if warmup.error is not None:
        raise RuntimeError(f"warm-up case failed: {warmup.error}")
    before = read_metrics(client)
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        runs = []
        for index in range(requests):
            scenario = scenarios[index % len(scenarios)]
            case_submission = {**submission, "request_id": scenario.request_id} if workload == "mixed" else submission
            runs.append(pool.submit(
                exercise_log_answer, client, case_submission, model_busy_retries=model_busy_retries, scenario=scenario,
            ))
        outcomes = [run.result() for run in runs]
    seconds = perf_counter() - started
    after = read_metrics(client)

    expected = Counter(item for outcome in outcomes for item in outcome.statuses)
    observed = {
        key: after.requests.get(key, 0) - before.requests.get(key, 0)
        for key in before.requests.keys() | after.requests.keys()
    }
    expected_by_route = counts_by_route(expected)
    observed_by_route = counts_by_route(observed)
    latencies = [outcome.elapsed_ms for outcome in outcomes if outcome.error is None]
    log_attempts = sum(outcome.log_attempts for outcome in outcomes)
    scenario_reports = {}
    confirmed_successes = confirmed_attempts = 0
    for scenario in scenarios:
        cases = [outcome for outcome in outcomes if outcome.scenario == scenario.name]
        succeeded = [outcome.elapsed_ms for outcome in cases if outcome.error is None]
        scenario_reports[scenario.name] = {
            "cases": len(cases),
            "successful": len(succeeded),
            "failed": len(cases) - len(succeeded),
            "successful_case_p95_ms": p95(succeeded),
        }
        if scenario.source is not None:
            confirmed_successes += len(succeeded)
            confirmed_attempts += sum(outcome.log_attempts for outcome in cases)

    stage_metrics, stage_counts_consistent = summarize_stage_delta(
        before, after, analyzed=(len(latencies), log_attempts), model_path=(confirmed_successes, confirmed_attempts),
    )
    return {
        "workload": workload,
        "request_id": submission["request_id"] if workload == "upstream" else None,
        "concurrency": concurrency,
        "cases": requests,
        "successful": len(latencies),
        "failed": requests - len(latencies),
        "errors": dict(Counter(outcome.error for outcome in outcomes if outcome.error is not None)),
        "scenarios": scenario_reports,
        "log_submission_attempts": log_attempts,
        "model_busy_cases": sum(outcome.busy_responses > 0 for outcome in outcomes),
        "model_busy_responses": sum(outcome.busy_responses for outcome in outcomes),
        "model_busy_retry_limit": model_busy_retries,
        "model_busy_retries": sum(outcome.busy_retries for outcome in outcomes),
        "recovered_cases": sum(outcome.busy_retries > 0 and outcome.error is None for outcome in outcomes),
        "wall_seconds": round(seconds, 3),
        "successful_cases_per_second": round(len(latencies) / seconds, 2),
        "successful_case_p50_ms": round(median(latencies), 2) if latencies else None,
        "successful_case_p95_ms": p95(latencies),
        "expected_metric_delta": expected_by_route,
        "observed_metric_delta": observed_by_route,
        "metric_counts_match": expected_by_route == observed_by_route,
        "stage_metrics": stage_metrics,
        "stage_counts_consistent": stage_counts_consistent,
    }
