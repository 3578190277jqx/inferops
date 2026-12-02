from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    kind: Literal["queue_ms", "ttft_ms", "http_status", "error"]
    value: float | str
    timestamp: AwareDatetime
    source: str = Field(min_length=1, max_length=120)
    provenance: Literal["measured", "simulated", "controlled_injection"]

    @model_validator(mode="after")
    def valid_value(self):
        if self.kind == "error":
            if self.value not in ("timeout", "unreachable", "http_429"):
                raise ValueError("unsupported error observation")
        elif not isinstance(self.value, float) or self.value < 0:
            raise ValueError("metric requires a non-negative number")
        if self.kind == "http_status" and (not self.value.is_integer() or not 100 <= self.value <= 599):
            raise ValueError("HTTP status must be an integer between 100 and 599")
        return self


class Incident(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=100)
    service: Literal["ollama-local", "inference-test"]
    window_start: AwareDatetime
    window_end: AwareDatetime
    observations: list[Observation] = Field(max_length=80)

    @model_validator(mode="after")
    def valid_window(self):
        if not 0 < (self.window_end - self.window_start).total_seconds() <= 3600:
            raise ValueError("incident window must be 1–3600 seconds long")
        return self

    def evidence(self) -> list[dict]:
        return [
            {"id": f"OBS-{i}", **row.model_dump(mode="json")}
            for i, row in enumerate(self.observations, 1)
            if self.window_start <= row.timestamp <= self.window_end
        ]


@dataclass(frozen=True)
class Finding:
    cause: str
    evidence_ids: list[str]
    conclusion: str
    recommended_action: str


def assess(incident: Incident) -> Finding:
    evidence = incident.evidence()
    throttled = next(
        (row for row in evidence if (row["kind"], row["value"]) in (("http_status", 429), ("error", "http_429"))),
        None,
    )
    if throttled:
        return Finding("upstream_rate_limited", [throttled["id"]], "收到了推理上游的 429 限流响应。",
                       "检查上游限额和并发。对允许重试的请求遵守 Retry-After，并限制重试次数。")
    timeout = next((row for row in evidence if (row["kind"], row["value"]) == ("error", "timeout")), None)
    if timeout:
        return Finding("upstream_timeout", [timeout["id"]], "本时间窗记录到上游超时。",
                       "分别检查连接等待、首 token 和总响应时长，区分超时发生在哪个阶段。")

    queues = [row for row in evidence if row["kind"] == "queue_ms"]
    latencies = [row for row in evidence if row["kind"] == "ttft_ms"]
    pairs = (
        (queue, latency)
        for queue in queues for latency in latencies
        if queue["source"] == latency["source"] and queue["timestamp"] == latency["timestamp"]
        and latency["value"] >= 300 and latency["value"] >= queue["value"] >= latency["value"] * 0.50
    )
    pair = next(pairs, None)
    if pair is not None:
        queue, latency = pair
        return Finding(
            "queue_delay", [queue["id"], latency["id"]],
            f"观测到一次端到端首 token 延迟为 {latency['value']:.0f} ms，其中排队耗时 {queue['value']:.0f} ms。",
            "先给待处理任务设置并发和排队上限，分别比较排队耗时和请求发出后的首 token 延迟。",
        )
    high_latency = next((latency for latency in latencies if latency["value"] >= 300), None)
    if high_latency is not None:
        matched_queue = next(
            (
                queue for queue in queues
                if queue["source"] == high_latency["source"]
                and queue["timestamp"] == high_latency["timestamp"]
                and queue["value"] <= high_latency["value"]
            ),
            None,

        )
        evidence_ids = [matched_queue['id'],high_latency["id"]] if matched_queue else [high_latency["id"]]
        return Finding(
            "high_latency_unknown_cause",
            evidence_ids,
            f"观测到一次端到端首 token 延迟为 {high_latency['value']:.0f} ms，但排队耗时未占主要时间或缺少对应排队记录。",
            "核对同一请求的排队耗时埋点，并排查模型推理、网络传输等其他阶段耗时。",
        )
    return Finding(
        "insufficient_evidence", [], "当前证据不足以判定原因。",
        "补充同一请求的排队和首 token 时长，或提供同一时间窗内的明确错误事件。",
    )

