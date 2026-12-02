import httpx

from inferops.http_benchmark import (
    CREATE_ROUTE,
    EVIDENCE_ROUTE,
    MIXED_SCENARIOS,
    QUESTION,
    UPSTREAM,
    LoadScenario,
    matches_result,
    run_http_load,
)


def demonstrate_log_answer(client: httpx.Client, log: dict, scenario: LoadScenario) -> dict:
    response = client.post(CREATE_ROUTE, json={"question": QUESTION})
    response.raise_for_status()
    pending = response.json()
    if response.status_code != 201 or pending["result"]["status"] != "needs_clarification":
        raise RuntimeError(f"{scenario.name} did not create a pending session")

    response = client.post(
        EVIDENCE_ROUTE.format(session_id=pending["session_id"]),
        json={**log, "request_id": scenario.request_id},
    )
    response.raise_for_status()
    payload = response.json()
    if not matches_result(payload, pending, scenario.request_id, scenario):
        raise RuntimeError(f"{scenario.name} log result does not match expectations")

    saved = client.get(f"{CREATE_ROUTE}/{pending['session_id']}")
    saved.raise_for_status()
    if saved.json() != payload["session"]:
        raise RuntimeError(f"{scenario.name} session readback differs from the response")

    finding = payload["finding"]
    result = payload["session"]["result"]
    return {
        "request_id": finding["request_id"],
        "status": result["status"],
        "source": finding["source"],
        "reason": finding["reason"],
        "log_lines": [record["line"] for record in finding["evidence"]],
        "citations": result["citations"],
        "answer": result["answer"],
        "next_action": finding["next_action"],
    }


def run_demo(client: httpx.Client, log: dict) -> dict:
    ready = client.get("/ready")
    if ready.status_code != 200:
        raise RuntimeError(f"readiness returned HTTP {ready.status_code}: {ready.text}")

    confirmed = demonstrate_log_answer(client, log, UPSTREAM)
    conflict_scenario = next(scenario for scenario in MIXED_SCENARIOS if scenario.name == "conflicting_logs")
    conflict = demonstrate_log_answer(client, log, conflict_scenario)
    benchmark = run_http_load(client, log, requests=8, concurrency=2, model_busy_retries=3, workload="mixed")
    passed = benchmark["failed"] == 0 and benchmark["metric_counts_match"] and benchmark["stage_counts_consistent"]
    measured = {
        stage: values["mean_ms"]
        for stage, values in benchmark["stage_metrics"].items()
        if values["mean_ms"] is not None
    }
    slowest = max(measured, key=measured.__getitem__) if measured and benchmark["stage_counts_consistent"] else None
    return {
        "status": "passed" if passed else "failed",
        "confirmed": confirmed,
        "conflict": conflict,
        "benchmark": benchmark,
        "slowest_stage": {"name": slowest, "mean_ms": measured[slowest]} if slowest is not None else None,
    }
