from collections.abc import Callable
from io import StringIO
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from inferops.evidence_qa import ConfirmedRateLimitSource, EvidenceModelBusy
from inferops.evidence_sessions import ConfirmationConflict, EvidenceSession, EvidenceSessions, SessionNotFound
from inferops.incident import Incident
from inferops.index import Chunk, Index
from inferops.log_evidence import LogFinding, LogScope, analyze_rate_limit, normalize_lab_logs
from inferops.monitoring import register_monitoring
from inferops.ollama import ProviderError
from inferops.timing import StageTimings
from inferops.workflow import Diagnose


class EvidenceQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1500)


class SourceConfirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: ConfirmedRateLimitSource


class LogSubmission(LogScope):
    jsonl: str = Field(min_length=1, max_length=128_000)
    log_format: Literal["normalized", "lab"] = "normalized"


class LogConfirmation(BaseModel):
    finding: LogFinding
    session: EvidenceSession


EVIDENCE_UNAVAILABLE = {
    "description": "Provider unavailable or evidence model at capacity",
    "headers": {
        "Retry-After": {"description": "Delay in seconds when the model is busy", "schema": {"type": "integer"}},
    },
}


def evidence_provider_error(exc: ProviderError) -> HTTPException:
    if exc.code == "invalid_verdict":
        return HTTPException(status_code=502, detail="evidence model returned an invalid response")
    return HTTPException(status_code=503, detail="evidence provider unavailable")


def create_app(
    diagnose: Diagnose, *, evidence_sessions: EvidenceSessions | None = None,
    readiness: Callable[[], dict[str, str]] | None = None,
) -> FastAPI:
    app = FastAPI(title="InferOps", version="0.1.0", docs_url=None, redoc_url=None)

    @app.get("/health")
    def health() -> dict:
        return {"status": "up", "scope": "application"}

    @app.post("/diagnoses", status_code=201)
    def run(incident: Incident) -> dict:
        return diagnose.run(incident)

    @app.get("/diagnoses/{run_id}")
    def replay(run_id: str) -> dict:
        result = diagnose.replay(run_id)
        if result is None:
            raise HTTPException(status_code=404, detail="diagnosis not found")
        return result

    report_timing = register_monitoring(app, readiness)
    if evidence_sessions is not None:
        register_evidence_routes(app, evidence_sessions, report_timing, diagnose.index)
        app.mount("/trace", StaticFiles(directory=Path(__file__).with_name("trace_ui"), html=True), name="trace-ui")

    return app


def register_evidence_routes(
    app: FastAPI, sessions: EvidenceSessions, report_timing: Callable[[str, StageTimings], None], index: Index,
) -> None:
    @app.exception_handler(EvidenceModelBusy)
    async def model_busy(_request: Request, _exc: EvidenceModelBusy) -> JSONResponse:
        return JSONResponse(
            {"detail": {"code": "evidence_model_busy", "message": "evidence model is at capacity"}},
            status_code=503,
            headers={"Retry-After": "1"},
        )

    @app.post(
        "/evidence-sessions", status_code=201, response_model=EvidenceSession,
        responses={502: {"description": "Invalid model response"}, 503: EVIDENCE_UNAVAILABLE},
    )
    def create_session(request: EvidenceQuestion, response: Response) -> EvidenceSession:
        try:
            session = sessions.create(request.question)
        except ProviderError as exc:
            raise evidence_provider_error(exc) from exc
        response.headers["Location"] = f"/evidence-sessions/{session.session_id}"
        return session

    @app.get(
        "/evidence-sessions/{session_id}", response_model=EvidenceSession,
        responses={404: {"description": "Unknown evidence session"}},
    )
    def get_session(session_id: UUID) -> EvidenceSession:
        try:
            return sessions.get(session_id.hex)
        except SessionNotFound as exc:
            raise HTTPException(status_code=404, detail="evidence session not found") from exc

    @app.get(
        "/evidence-sessions/{session_id}/citations/{citation_id}", response_model=Chunk,
        responses={404: {"description": "Unknown session, unissued citation, or unindexed revision"}},
    )
    def get_citation(session_id: UUID, citation_id: str) -> Chunk:
        session = get_session(session_id)
        if citation_id not in session.result.citations:
            raise HTTPException(status_code=404, detail="citation not issued for this session")
        chunk = index.get_chunk(citation_id)
        if chunk is None:
            raise HTTPException(status_code=404, detail="citation revision not indexed")
        return chunk

    @app.put(
        "/evidence-sessions/{session_id}/source", response_model=EvidenceSession,
        responses={
            404: {"description": "Unknown evidence session"},
            409: {"description": "The session cannot accept the specified source"},
            502: {"description": "Invalid model response"},
            503: EVIDENCE_UNAVAILABLE,
        },
    )
    def confirm_source(session_id: UUID, request: SourceConfirmation) -> EvidenceSession:
        try:
            return sessions.confirm(session_id.hex, request.source)
        except SessionNotFound as exc:
            raise HTTPException(status_code=404, detail="evidence session not found") from exc
        except ConfirmationConflict as exc:
            raise HTTPException(status_code=409, detail="evidence session cannot accept this source") from exc
        except ProviderError as exc:
            raise evidence_provider_error(exc) from exc

    @app.post(
        "/evidence-sessions/{session_id}/log-evidence", response_model=LogConfirmation,
        responses={
            404: {"description": "Unknown evidence session"},
            409: {"description": "Log source conflicts with the session"},
            422: {"description": "Invalid scope or malformed JSONL record"},
            502: {"description": "Invalid model response"},
            503: EVIDENCE_UNAVAILABLE,
        },
    )
    def submit_log_evidence(session_id: UUID, request: LogSubmission) -> LogConfirmation:
        timings = StageTimings()
        try:
            try:
                with (
                    timings.measure("log_analysis"),
                    StringIO(request.jsonl.removeprefix("\ufeff"), newline=None) as lines,
                ):
                    records = normalize_lab_logs(lines) if request.log_format == "lab" else lines
                    finding = analyze_rate_limit(records, request)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            if finding.source is None:
                session = sessions.get(session_id.hex)
            else:
                session = sessions.confirm(
                    session_id.hex, finding.source, log_evidence=finding, timings=timings,
                )
            return LogConfirmation(finding=finding, session=session)
        except SessionNotFound as exc:
            raise HTTPException(status_code=404, detail="evidence session not found") from exc
        except ConfirmationConflict as exc:
            raise HTTPException(status_code=409, detail="evidence session cannot accept this source") from exc
        except ProviderError as exc:
            raise evidence_provider_error(exc) from exc
        finally:
            report_timing(session_id.hex, timings)
