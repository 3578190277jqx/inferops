from dataclasses import dataclass
import json
import re
from threading import BoundedSemaphore
from typing import Annotated, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from inferops.index import Chunk
from inferops.ollama import Ollama, ProviderError


class EvidenceModelBusy(RuntimeError):
    pass


def limit_evidence_judge(
    judge: Callable[[str, list[Chunk]], dict], *, max_concurrent: int,
) -> Callable[[str, list[Chunk]], dict]:
    if max_concurrent < 1:
        raise ValueError("evidence model concurrency must be positive")
    slots = BoundedSemaphore(max_concurrent)

    def limited(question: str, candidates: list[Chunk]) -> dict:
        if not slots.acquire(blocking=False):
            raise EvidenceModelBusy
        try:
            return judge(question, candidates)
        finally:
            slots.release()

    return limited


AnswerStatus = Literal["answered", "needs_clarification", "insufficient_evidence"]
ConfirmedRateLimitSource = Literal["upstream-429", "gateway-429"]
RateLimitSource = ConfirmedRateLimitSource | Literal["unconfirmed"]
RATE_LIMIT_SOURCE_FACTS: dict[ConfirmedRateLimitSource, str] = {
    "upstream-429": "请求已转发到模型供应商，供应商响应 HTTP 429。",
    "gateway-429": "请求未转发，网关在转发前拦截并返回 HTTP 429。",
}
HTTP_429 = re.compile(r"(?<![A-Za-z0-9])(?:HTTP\s*)?429(?![A-Za-z0-9])", re.IGNORECASE)
UNCERTAIN_SOURCE = re.compile(r"不确定|无法确认|未确认|不清楚|是否|可能|疑似|如果|假设|没有证据|并非|不是|还是")
UPSTREAM_RESPONSE = re.compile(
    r"(?:供应商|上游)(?:的?(?:接口|服务))?\s*(?:已|又)?(?:返回|响应|回复)(?:了)?"
    r"\s*(?:HTTP\s*)?(?:状态码?\s*(?:为\s*)?)?429(?!\d)"
    r"|(?:供应商|上游)的?\s*(?:HTTP\s*)?429\s*响应",
    re.IGNORECASE,
)
GATEWAY_REJECTION = re.compile(r"(?:未(?:被)?|没有|还没)转发|转发前.{0,8}(?:拒绝|拦截)|入口.{0,8}(?:规则命中|拒绝|拦截)")
RATE_LIMIT_TROUBLESHOOTING = re.compile(r"核对|限流|限额|配额|限制|并发|重试|排查|处理|原因|怎么办|怎么查|怎么解决|为什么")
LIMIT_CHECK_QUESTION = re.compile(r"(?:核对|检查|查看|排查)\s*哪些\s*(?:限制|限额|配额)")
LIMIT_CHECK_SECTION = re.compile(r"^#{1,6}\s+优先排查")


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    selected: list[Annotated[int, Field(ge=1)]] = Field(max_length=3)


@dataclass(frozen=True)
class EvidenceAnswer:
    status: AnswerStatus
    reason: str
    answer: str
    citations: list[str]
    candidate_ids: list[str]


def _rate_limit_source(question: str) -> RateLimitSource | None:
    if not HTTP_429.search(question):
        return None
    # Source evidence comes from the reported event, never from retrieved runbook text.
    statements = [
        statement for statement in re.split(r"[，,。；;！!？?\n]", question)
        if not UNCERTAIN_SOURCE.search(statement) and not statement.rstrip().endswith("吗")
    ]
    upstream = any(UPSTREAM_RESPONSE.search(statement) for statement in statements)
    gateway = any("网关" in statement for statement in statements) and any(
        GATEWAY_REJECTION.search(statement) for statement in statements
    )
    if upstream != gateway:
        return "upstream-429" if upstream else "gateway-429"
    if upstream or RATE_LIMIT_TROUBLESHOOTING.search(question) or question.rstrip(" 。！!?？").endswith("429"):
        return "unconfirmed"
    return None


def answer_from_candidates(
    question: str, candidates: list[Chunk], judge: Callable[[str, list[Chunk]], dict],
    *, confirmed_source: ConfirmedRateLimitSource | None = None,
) -> EvidenceAnswer:
    candidate_ids = [candidate.citation_id for candidate in candidates]
    source = confirmed_source if confirmed_source is not None else _rate_limit_source(question)
    if source == "unconfirmed":
        return EvidenceAnswer(
            "needs_clarification", "rate_limit_source_unconfirmed",
            "这次请求是否已转发给模型供应商？请确认是网关转发前拦截，还是已转发且供应商返回 429。",
            [], candidate_ids,
        )
    if source is not None:
        candidates = [candidate for candidate in candidates if candidate.document == source]
        if confirmed_source is not None and LIMIT_CHECK_QUESTION.search(question):
            candidates = [candidate for candidate in candidates if LIMIT_CHECK_SECTION.match(candidate.text)]

    def abstain(reason: str) -> EvidenceAnswer:
        answer = "暂时无法校验证据。" if reason == "judge_unavailable" else "当前手册缺少足够依据。"
        return EvidenceAnswer("insufficient_evidence", reason, answer, [], candidate_ids)

    passages = [
        (chunk, text)
        for chunk in candidates
        if (text := "\n".join(
            line for line in chunk.text.splitlines() if not line.lstrip().startswith("#")
        ).strip())
    ]
    if not passages:
        return abstain("no_candidates")
    try:
        verdict = Verdict.model_validate(judge(question, [chunk for chunk, _ in passages]))
    except ProviderError:
        return abstain("judge_unavailable")
    except (ValidationError, json.JSONDecodeError):
        return abstain("invalid_verdict")

    if not verdict.selected:
        return abstain("not_supported")
    if any(source > len(passages) for source in verdict.selected):
        return abstain("invalid_verdict")
    verified = [passages[source - 1] for source in dict.fromkeys(verdict.selected)]
    citations = list(dict.fromkeys(chunk.citation_id for chunk, _ in verified))
    answer = "\n\n".join(text for _, text in verified)
    return EvidenceAnswer("answered", "verified_passages", answer, citations, candidate_ids)


class EvidenceConversation:
    def __init__(
        self,
        search: Callable[[str, ConfirmedRateLimitSource | None], list[Chunk]],
        judge: Callable[[str, list[Chunk]], dict],
        *,
        pending_question: str | None = None,
    ):
        self._search = search
        self._judge = judge
        self._pending_question = pending_question

    @property
    def awaiting_clarification(self) -> bool:
        return self._pending_question is not None

    def ask(self, question: str) -> EvidenceAnswer:
        result = answer_from_candidates(question, self._search(question, None), self._judge)
        self._pending_question = question if result.status == "needs_clarification" else None
        return result

    def confirm_source(self, source: ConfirmedRateLimitSource) -> EvidenceAnswer:
        if self._pending_question is None:
            raise ValueError("no pending question to clarify")
        if source not in RATE_LIMIT_SOURCE_FACTS:
            raise ValueError("unknown rate-limit source")

        # A later explicit confirmation resolves conflicting details in the first turn.
        question = f"{RATE_LIMIT_SOURCE_FACTS[source]}\n原问题：{self._pending_question}"
        result = answer_from_candidates(
            question, self._search(question, source), self._judge, confirmed_source=source,
        )
        if result.reason not in {"judge_unavailable", "invalid_verdict"}:
            self._pending_question = None
        return result


def judge_with_ollama(server: Ollama, model: str, question: str, candidates: list[Chunk]) -> dict:
    data = {
        "问题": question,
        "候选": [{"id": number, "text": chunk.text} for number, chunk in enumerate(candidates, 1)],
    }
    prompt = (
        "从候选运维手册中找出能直接回答问题的片段编号。"
        "如果片段提供了问题所需的判断依据、检查项或操作方法，选择该片段。"
        "同义表达可以匹配。只挑直接有用的片段。"
        "问要核对哪些限制时，选择列出具体检查项的原文。只确认错误来源或泛称需要检查的段落不够。"
        "如果所有片段只有共同词语、主题相近，或者没有针对所问对象或操作的依据，返回空数组。"
        "输出 JSON，selected 只写候选编号。\n"
        + json.dumps(data, ensure_ascii=False)
    )
    response = server.generate(model, prompt, output_limit=96, json_format=Verdict.model_json_schema())
    return json.loads(response.text)
