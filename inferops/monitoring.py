from collections.abc import Callable
import json
import logging
from time import perf_counter

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from starlette.middleware.base import RequestResponseEndpoint

from inferops.ollama import Ollama, ProviderError
from inferops.timing import STAGE_DURATION_METRIC, StageTimings


PROBE_ROUTES = frozenset({"/health", "/ready", "/metrics"})
HTTP_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
logger = logging.getLogger("uvicorn.error.inferops")


def check_ollama_readiness(server: Ollama, *, embedding_model: str, answer_model: str) -> dict[str, str]:
    checks = {"ollama": "ok", "embedding_model": "unknown", "answer_model": "unknown"}
    try:
        models = server.document("GET", "/api/tags", timeout=2.0).get("models")
    except ProviderError as exc:
        checks["ollama"] = "invalid_response" if exc.code == "malformed_payload" else "unavailable"
        return checks
    if not isinstance(models, list) or any(not isinstance(item, dict) for item in models):
        checks["ollama"] = "invalid_response"
        return checks

    installed = {
        name for item in models for name in (item.get("model"), item.get("name")) if isinstance(name, str)
    }
    for check, model in (("embedding_model", embedding_model), ("answer_model", answer_model)):
        tag = model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"
        checks[check] = "ok" if model in installed or tag in installed else "missing"
    return checks


def register_monitoring(
    app: FastAPI, readiness: Callable[[], dict[str, str]] | None,
) -> Callable[[str, StageTimings], None]:
    registry = CollectorRegistry()
    labels = ("method", "route", "status")
    requests = Counter(
        "inferops_http_requests_total", "HTTP requests by route template and status", labels, registry=registry,
    )
    duration = Histogram(
        "inferops_http_request_duration_seconds", "Time to produce the HTTP response in seconds", labels,
        buckets=(0.005, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60), registry=registry,
    )
    stage_duration = Histogram(
        STAGE_DURATION_METRIC, "Elapsed time in each log evidence stage", ("stage",),
        buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
        registry=registry,
    )

    @app.middleware("http")
    async def observe(request: Request, call_next: RequestResponseEndpoint) -> Response:
        started = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = getattr(request.scope.get("route"), "path", "unmatched")
            if route not in PROBE_ROUTES:
                method = request.method if request.method in HTTP_METHODS else "OTHER"
                requests.labels(method, route, str(status)).inc()
                duration.labels(method, route, str(status)).observe(perf_counter() - started)

    @app.get("/ready", responses={503: {"description": "Dependencies are not ready"}}, tags=["monitoring"])
    def ready() -> JSONResponse:
        checks = readiness() if readiness is not None else {"dependencies": "not_configured"}
        is_ready = bool(checks) and all(value == "ok" for value in checks.values())
        return JSONResponse(
            {"status": "ready" if is_ready else "not_ready", "checks": checks},
            status_code=200 if is_ready else 503,
        )

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST})

    def report_timing(session_id: str, timings: StageTimings) -> None:
        for stage, seconds in timings.seconds.items():
            stage_duration.labels(stage).observe(seconds)
        logger.info("%s", json.dumps({
            "event": "log_evidence_stage_timing",
            "session_id": session_id,
            "stage_ms": {stage: round(seconds * 1000, 2) for stage, seconds in timings.seconds.items()},
        }))

    return report_timing
