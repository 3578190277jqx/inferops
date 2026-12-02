from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Callable, TypedDict
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from inferops.incident import Incident, assess
from inferops.index import Index, IndexError
from inferops.ollama import ProviderError


class State(TypedDict, total=False):
    run_id: str
    incident: dict
    observations: list[dict]
    finding: dict
    references: list[dict]
    retrieval_mode: str
    retrieval_error: str
    mode: str
    provider_error: str
    summary: str
    citations: list[str]
    steps: list[dict]


case_queries = {
    "queue_delay": "推理服务排队 首 token 延迟 TTFT admission queue",
    "upstream_rate_limited": "上游 HTTP 429 限流 Retry-After",
    "upstream_timeout": "推理上游超时 timeout 连接 首 token 总延迟",
}

case_runbooks = {
    "queue_delay": "queue-delay",
    "upstream_rate_limited": "upstream-429",
    "upstream_timeout": "upstream-timeout",
}


class Diagnose:
    def __init__(self, checkpoints: Path, index: Index, generate: Callable[[dict], dict] | None):
        self.checkpoints, self.index, self.generate = checkpoints, index, generate
        self.checkpoints.parent.mkdir(parents=True, exist_ok=True)
        self.graph = StateGraph(State)
        self.graph.add_node("collect", self.collect)
        self.graph.add_node("assess", self.assessment)
        self.graph.add_node("retrieve", self.retrieve)
        self.graph.add_node("summarize", self.summarize)
        self.graph.add_edge(START, "collect")
        self.graph.add_edge("collect", "assess")
        self.graph.add_edge("assess", "retrieve")
        self.graph.add_edge("retrieve", "summarize")
        self.graph.add_edge("summarize", END)

    @staticmethod
    def trace(state: State, name: str, started: float) -> list[dict]:
        return [*state.get("steps", []), {
            "node": name, "elapsed_ms": round((perf_counter() - started) * 1000, 2),
        }]

    def collect(self, state: State) -> dict:
        started = perf_counter()
        rows = Incident.model_validate(state["incident"]).evidence()
        return {"observations": rows, "steps": self.trace(state, "collect", started)}

    def assessment(self, state: State) -> dict:
        started = perf_counter()
        core = asdict(assess(Incident.model_validate(state["incident"])))
        return {"finding": core, "steps": self.trace(state, "assess", started)}

    def retrieve(self, state: State) -> dict:
        started = perf_counter()
        cause = state["finding"]["cause"]
        mode, error, hits = "skipped", "", []
        if cause in case_queries:
            try:
                hits = self.index.search(case_queries[cause], limit=3)
                mode = "hybrid"
            except (ProviderError, IndexError) as exc:
                error = exc.code if isinstance(exc, ProviderError) else "index_needs_rebuild"
                try:
                    hits = self.index.search(case_queries[cause], mode="lexical", limit=3)
                    mode = "lexical"
                except IndexError:
                    mode = "unavailable"
        return {
            "references": [asdict(hit) for hit in hits], "retrieval_mode": mode,
            "retrieval_error": error, "steps": self.trace(state, "retrieve", started),
        }

    def summarize(self, state: State) -> dict:
        started = perf_counter()
        core = state["finding"]
        runbook = case_runbooks.get(core["cause"])
        references = [ref for ref in state["references"] if ref["document"] == runbook]
        allowed = core["evidence_ids"] + [ref["citation_id"] for ref in references]
        result = {
            "summary": core["conclusion"] + " " + core["recommended_action"],
            "citations": allowed,
            "mode": "rules", "provider_error": "",
        }
        if self.generate is not None and core["evidence_ids"]:
            facts = [row for row in state["observations"] if row["id"] in core["evidence_ids"]]
            try:
                reply = self.generate({"finding": core, "evidence": facts, "references": references})
                citations = reply.get("citations")
                summary = reply.get("summary")
                if (
                    not isinstance(citations, list)
                    or any(not isinstance(item, str) or item not in allowed for item in citations)
                    or not all(item in citations for item in core["evidence_ids"])
                ):
                    raise ProviderError("invalid_citations")
                if not isinstance(summary, str) or not 1 <= len(summary.strip()) <= 400:
                    raise ProviderError("invalid_summary")
                result.update(summary=summary.strip(), citations=list(dict.fromkeys(citations)), mode="ollama")
            except ProviderError as exc:
                result["provider_error"] = exc.code
        result["steps"] = self.trace(state, "summarize", started)
        return result

    def run(self, incident: Incident) -> dict:
        run_id = uuid4().hex
        with SqliteSaver.from_conn_string(str(self.checkpoints)) as saver:
            return self.graph.compile(checkpointer=saver).invoke(
                {"run_id": run_id, "incident": incident.model_dump(mode="json")},
                {"configurable": {"thread_id": run_id}},
            )

    def replay(self, run_id: str) -> dict | None:
        if not self.checkpoints.exists():
            return None
        with SqliteSaver.from_conn_string(str(self.checkpoints)) as saver:
            state = self.graph.compile(checkpointer=saver).get_state({"configurable": {"thread_id": run_id}})
        if "summary" not in state.values:
            return None
        return state.values
