import pytest

from inferops.evidence_qa import EvidenceConversation, answer_from_candidates
from inferops.index import Chunk
from inferops.ollama import ProviderError


PASSAGE = "如果上游返回 Retry-After，对允许重试的请求按提示等待，并限制重试次数。"
QUESTION = "收到 Retry-After 后，什么时候重试？"
CHUNK = Chunk("upstream-429", "v1", 8, 10, f"## 如何处理\n{PASSAGE}", "upstream-429@v1:L8-10")
GATEWAY = Chunk(
    "gateway-429", "v1", 13, 18, "## 优先排查本地网关\n核对限流规则、作用范围和并发。", "gateway-429@v1:L13-18",
)
UPSTREAM_LIMITS = Chunk(
    "upstream-429", "v1", 6, 8, "## 优先排查\n检查账户额度和并发。", "upstream-429@v1:L6-8",
)
UNCONFIRMED = "模型服务返回 HTTP 429，要核对哪些限制？"


def test_confirmed_answer_uses_verbatim_quote_and_resolved_citation():
    result = answer_from_candidates(
        QUESTION, [CHUNK], lambda *_: {"selected": [1]},
    )
    assert result.status == "answered"
    assert result.answer == PASSAGE
    assert result.citations == [CHUNK.citation_id]


def test_similar_candidate_can_still_be_insufficient():
    result = answer_from_candidates(
        "GPU 显存不足怎么查？", [CHUNK], lambda *_: {"selected": []},
    )
    assert result.status == "insufficient_evidence"
    assert result.reason == "not_supported"
    assert result.citations == []
    assert result.candidate_ids == [CHUNK.citation_id]


@pytest.mark.parametrize("question", [
    "模型服务返回 HTTP 429，要核对哪些限制？",
    "收到 429",
    "网关返回 HTTP 429，要核对哪些限额？",
    "不确定是否是上游返回 HTTP 429，应该怎么排查？",
    "网关确认转发前拒绝了请求，供应商又返回了 HTTP 429，怎么处理？",
])
def test_rate_limit_without_consistent_source_asks_before_judging(question):
    def judge(*_):
        pytest.fail("judge must not decide an unconfirmed source from retrieved text")

    result = answer_from_candidates(question, [GATEWAY, CHUNK], judge)
    assert result.status == "needs_clarification"
    assert result.reason == "rate_limit_source_unconfirmed"
    assert "是否已转发" in result.answer
    assert result.citations == []
    assert result.candidate_ids == [GATEWAY.citation_id, CHUNK.citation_id]


@pytest.mark.parametrize(("question", "expected"), [
    ("请求已经转发到模型供应商，供应商响应 HTTP 429。要核对哪些限额？", UPSTREAM_LIMITS),
    ("请求未转发，网关记录入口限流规则命中并返回 HTTP 429。要核对哪些限额？", GATEWAY),
])
def test_confirmed_rate_limit_source_scopes_the_evidence(question, expected):
    def judge(_question, eligible):
        assert eligible == [expected]
        return {"selected": [1]}

    result = answer_from_candidates(question, [GATEWAY, UPSTREAM_LIMITS], judge)
    assert result.status == "answered"
    assert result.citations == [expected.citation_id]
    assert result.candidate_ids == [GATEWAY.citation_id, UPSTREAM_LIMITS.citation_id]


def test_known_rate_limit_source_does_not_use_other_sources_as_fallback():
    def judge(*_):
        pytest.fail("no evidence for confirmed source")

    result = answer_from_candidates("供应商返回 HTTP 429，要核对哪些限额？", [GATEWAY], judge)
    assert result.status == "insufficient_evidence"
    assert result.reason == "no_candidates"
    assert result.citations == []


def test_gateway_menu_question_can_still_be_insufficient():
    result = answer_from_candidates(
        "网关返回 HTTP 429，管理控制台里应该点击哪些菜单才能看到当前令牌余额？",
        [GATEWAY, CHUNK], lambda *_: {"selected": []},
    )
    assert result.status == "insufficient_evidence"
    assert result.reason == "not_supported"


@pytest.mark.parametrize(("source", "fact", "expected"), [
    ("upstream-429", "供应商响应 HTTP 429", UPSTREAM_LIMITS),
    ("gateway-429", "请求未转发", GATEWAY),
])
def test_conversation_retrieves_again_with_the_original_question_and_confirmed_source(source, fact, expected):
    searches = []
    gateway_intro = Chunk("gateway-429", "v1", 1, 4, "# 本地网关\n需要核对相应额度。", "gateway-429@v1:L1-4")

    def search(query, document):
        searches.append((query, document))
        return [CHUNK] if len(searches) == 1 else [CHUNK, gateway_intro, GATEWAY, UPSTREAM_LIMITS]

    def judge(question, eligible):
        assert UNCONFIRMED in question and fact in question
        assert eligible == [expected]
        return {"selected": [1]}

    conversation = EvidenceConversation(search, judge)
    first = conversation.ask(UNCONFIRMED)
    assert first.status == "needs_clarification"
    assert searches == [(UNCONFIRMED, None)]
    assert conversation.awaiting_clarification

    answer = conversation.confirm_source(source)
    assert len(searches) == 2
    query, document = searches[1]
    assert UNCONFIRMED in query and fact in query and document == source
    assert answer.answer == expected.text.split("\n", 1)[1]
    assert answer.citations == [expected.citation_id]
    assert not conversation.awaiting_clarification


def test_confirmation_requires_a_pending_question_and_known_source():
    def search(query, document):
        assert query == UNCONFIRMED
        assert document is None
        return [CHUNK]

    conversation = EvidenceConversation(search, lambda *_: {"selected": []})
    with pytest.raises(ValueError, match="no pending"):
        conversation.confirm_source("upstream-429")

    conversation.ask(UNCONFIRMED)
    with pytest.raises(ValueError, match="unknown"):
        conversation.confirm_source("unconfirmed")
    assert conversation.awaiting_clarification


def test_new_question_replaces_pending_question_and_state_is_session_local():
    first = EvidenceConversation(lambda *_: [CHUNK], lambda *_: {"selected": [1]})
    second = EvidenceConversation(lambda *_: [CHUNK], lambda *_: {"selected": [1]})

    first.ask(UNCONFIRMED)
    assert first.awaiting_clarification and not second.awaiting_clarification
    assert first.ask(QUESTION).status == "answered"
    assert not first.awaiting_clarification


def test_conversation_can_retry_after_evidence_model_error():
    attempts = 0

    def judge(*_):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ProviderError("timeout")
        return {"selected": [1]}

    conversation = EvidenceConversation(lambda *_: [UPSTREAM_LIMITS], judge)
    conversation.ask(UNCONFIRMED)
    assert conversation.confirm_source("upstream-429").reason == "judge_unavailable"
    assert conversation.awaiting_clarification
    assert conversation.confirm_source("upstream-429").status == "answered"
    assert not conversation.awaiting_clarification


@pytest.mark.parametrize("decision", [
    {},
    {"selected": [2]},
    {"selected": [0]},
    {"selected": ["1"]},
    {"selected": [1], "answer": "重试前请固定等待十五秒。"},
])
def test_invalid_decision_cannot_turn_into_a_cited_answer(decision):
    result = answer_from_candidates(QUESTION, [CHUNK], lambda *_: decision)
    assert result.status == "insufficient_evidence"
    assert result.reason == "invalid_verdict"
    assert result.citations == []


def test_absent_candidates_skip_the_judge():
    def judge(*_):
        pytest.fail("judge must not run with zero candidates")

    result = answer_from_candidates(QUESTION, [], judge)
    assert result.reason == "no_candidates"


def test_heading_alone_cannot_be_used_as_evidence():
    heading = Chunk("upstream-429", "v1", 1, 2, "# 推理上游返回 HTTP 429", "upstream-429@v1:L1-2")

    def judge(_question, eligible):
        assert [item.citation_id for item in eligible] == [CHUNK.citation_id]
        return {"selected": [1]}

    result = answer_from_candidates(QUESTION, [heading, CHUNK], judge)
    assert result.answer == PASSAGE
    assert result.candidate_ids == [heading.citation_id, CHUNK.citation_id]


def test_provider_failure_returns_the_evidence_boundary():
    def judge(*_):
        raise ProviderError("timeout")

    result = answer_from_candidates(QUESTION, [CHUNK], judge)
    assert result.status == "insufficient_evidence"
    assert result.reason == "judge_unavailable"
    assert result.citations == []
