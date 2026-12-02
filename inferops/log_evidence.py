from collections.abc import Iterable
import json
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator


LogEventType = Literal[
    "gateway_rate_limited", "upstream_dispatched", "upstream_response", "upstream_timeout", "client_response",
]
RequestId = Annotated[str, Field(min_length=1, max_length=120, pattern=r"^\S+$")]
LAB_EVENT_PREFIX = "inferops.assistant - INFEROPS_AI_EVENT "


class LogScope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: RequestId
    window_start: AwareDatetime
    window_end: AwareDatetime

    @model_validator(mode="after")
    def validate_window(self):
        if not 0 < (self.window_end - self.window_start).total_seconds() <= 3600:
            raise ValueError("log window must be positive and at most one hour")
        return self


class LogEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: RequestId
    timestamp: AwareDatetime
    event: LogEventType
    status: Annotated[int, Field(ge=100, le=599, strict=True)] | None = None

    @model_validator(mode="after")
    def validate_status(self):
        if self.event in {"upstream_dispatched", "upstream_timeout"}:
            if self.status is not None:
                raise ValueError("dispatch and timeout events cannot have a response status")
        elif self.status is None:
            raise ValueError("response event requires a status")
        if self.event == "gateway_rate_limited" and self.status != 429:
            raise ValueError("gateway rate limiting requires status 429")
        return self


class LogEvidence(LogEvent):
    line: int


class LogFinding(BaseModel):
    request_id: str
    status: Literal["confirmed", "needs_clarification", "insufficient_evidence"]
    source: Literal["gateway-429", "upstream-429"] | None = None
    reason: str
    next_action: str
    evidence: list[LogEvidence]


def normalize_lab_logs(lines: Iterable[str]) -> Iterable[str]:
    for number, line in enumerate(lines, 1):
        prefix, marker, body = line.partition(LAB_EVENT_PREFIX)
        if not marker or (prefix and not prefix.endswith("] ")):
            yield "\n"
            continue
        try:
            fields = json.loads(body)
            projected = {
                "timestamp": fields["timestamp"],
                "request_id": fields["traceId"],
                "event": fields["event"],
            }
            if "status" in fields:
                projected["status"] = fields["status"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid lab assistant log record at line {number}") from exc
        yield json.dumps(projected, ensure_ascii=False) + "\n"


def analyze_rate_limit(lines: Iterable[str], scope: LogScope) -> LogFinding:
    events = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            event = LogEvent.model_validate_json(line)
        except ValidationError as exc:
            raise ValueError(f"invalid log record at line {number}") from exc
        if event.request_id == scope.request_id and scope.window_start <= event.timestamp <= scope.window_end:
            events.append(LogEvidence(line=number, **event.model_dump()))
    # Files from different components can arrive out of chronological order.
    events.sort(key=lambda event: event.timestamp)

    gateway = next((event for event in events if event.event == "gateway_rate_limited"), None)
    dispatch = next((event for event in events if event.event == "upstream_dispatched"), None)
    response = next((event for event in events if event.event == "upstream_response"), None)
    timeout = next((event for event in events if event.event == "upstream_timeout"), None)
    upstream_429 = [event for event in events if event.event == "upstream_response" and event.status == 429]
    client_429 = next(
        (event for event in events if event.event == "client_response" and event.status == 429), None,
    )

    if gateway is not None:
        contradiction = dispatch or response or timeout
        if contradiction is not None:
            return LogFinding(
                request_id=scope.request_id, status="needs_clarification", reason="conflicting_dispatch_evidence",
                next_action="核对网关拒绝记录和派发记录是否属于同一次请求。",
                evidence=[gateway, contradiction],
            )
        return LogFinding(
            request_id=scope.request_id, status="confirmed", source="gateway-429",
            reason="gateway_rejected_before_dispatch", next_action="核对网关限流规则、作用范围和配额。",
            evidence=[gateway],
        )

    if upstream_429:
        paired = next(
            (event for event in upstream_429 if dispatch is not None and dispatch.timestamp <= event.timestamp),
            None,
        )
        if paired is not None and dispatch is not None:
            return LogFinding(
                request_id=scope.request_id, status="confirmed", source="upstream-429",
                reason="dispatched_then_upstream_429", next_action="核对供应商账户额度、请求速率和并发限制。",
                evidence=[dispatch, paired],
            )
        return LogFinding(
            request_id=scope.request_id, status="needs_clarification", reason="dispatch_not_confirmed",
            next_action="补充同一次请求中早于上游 429 响应的派发记录。",
            evidence=[upstream_429[0]],
        )

    if client_429 is not None:
        return LogFinding(
            request_id=scope.request_id, status="needs_clarification", reason="client_429_only",
            next_action="补充网关转发前拒绝记录，或转发记录和供应商的响应状态。",
            evidence=[client_429],
        )

    if timeout is not None:
        evidence = [dispatch, timeout] if dispatch is not None and dispatch.timestamp <= timeout.timestamp else [timeout]
        return LogFinding(
            request_id=scope.request_id, status="needs_clarification", reason="upstream_timeout_without_429",
            next_action="核对上游连接和响应超时。若要判断 429 来源，请补充同一请求的状态码记录。",
            evidence=evidence,
        )

    return LogFinding(
        request_id=scope.request_id, status="insufficient_evidence", reason="no_matching_429",
        next_action="核对请求 ID 与时间窗，并提供该请求的 429 观测记录。",
        evidence=[],
    )
