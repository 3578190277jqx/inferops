import pytest

from inferops.index import Chunk
from inferops.rerank import first_document_rank, rerank, summarize_ranks


GATEWAY = Chunk("gateway-429", "v1", 1, 6, "本地网关在转发前拒绝请求。", "gateway-429@v1:L1-6")
UPSTREAM = Chunk("upstream-429", "v1", 3, 5, "请求已发往模型上游，收到 429。", "upstream-429@v1:L3-5")
QUESTION = "本地网关未转发就返回 429，应该查什么？"


def test_pairs_each_chunk_with_question_and_preserves_citations():
    original = [UPSTREAM, GATEWAY]

    def score(pairs):
        assert pairs == [(QUESTION, UPSTREAM.text), (QUESTION, GATEWAY.text)]
        return [-1.0, 2.5]

    ordered = rerank(QUESTION, original, score)
    assert [row.chunk.citation_id for row in ordered] == [GATEWAY.citation_id, UPSTREAM.citation_id]
    assert [row.rank_before for row in ordered] == [2, 1]
    assert [row.score for row in ordered] == [2.5, -1.0]
    assert original == [UPSTREAM, GATEWAY]


def test_equal_scores_keep_the_original_order():
    ordered = rerank(QUESTION, [UPSTREAM, GATEWAY], lambda _: [0.5, 0.5])
    assert [row.chunk for row in ordered] == [UPSTREAM, GATEWAY]


def test_no_candidates_skip_scoring():
    def unexpected(_):
        pytest.fail("empty results do not need to be scored")

    assert rerank(QUESTION, [], unexpected) == []


@pytest.mark.parametrize("scores", [[0.3], [0.3, float("nan")], [0.3, 0.4, 0.5]])
def test_invalid_model_scores_are_rejected(scores):
    with pytest.raises(ValueError):
        rerank(QUESTION, [UPSTREAM, GATEWAY], lambda _: scores)


def test_metrics_count_a_missed_question_in_denominator():
    metrics = summarize_ranks([1, 2, None])
    assert metrics == {"samples": 3, "top1": 1, "hits": 2, "mrr": 0.5}


def test_passage_rank_requires_the_correct_document_and_labeled_text():
    evidence = "检查网关并发上限。"
    other = Chunk("other", "v1", 1, 2, evidence, "other@v1:L1-2")
    supporting = Chunk("gateway-429", "v1", 8, 10, evidence, "gateway-429@v1:L8-10")
    candidates = [GATEWAY, other, supporting]

    assert first_document_rank(candidates, "gateway-429") == 1
    assert first_document_rank(candidates, "gateway-429", evidence_text=evidence) == 3
    assert first_document_rank(candidates[:2], "gateway-429", evidence_text=evidence) is None
