from contextlib import closing
from pathlib import Path
import sqlite3

import pytest

from inferops.index import Index, IndexError, chunks_for


class ExampleEmbedding:
    def __init__(self, identity="test@1"):
        self.identity = identity

    def embed(self, texts):
        return [[0.0, 1.0] if "队列" in text else [1.0, 0.0] for text in texts]


def make_index(tmp_path: Path):
    corpus = tmp_path / "runbooks"
    corpus.mkdir()
    (corpus / "queue.md").write_text("# 队列\n\n推理队列延迟与排队。", encoding="utf8")
    (corpus / "429.md").write_text("# HTTP\n\n上游 HTTP 429 限流。", encoding="utf8")
    db = tmp_path / "index.sqlite"
    index = Index(db, ExampleEmbedding())
    index.rebuild(corpus)
    return index, corpus, db


def test_lexical_and_hybrid_find_exact_error_code(tmp_path):
    index, _, _ = make_index(tmp_path)
    for mode in ("lexical", "hybrid"):
        assert index.search("HTTP 429", mode=mode)[0].document == "429"


def test_document_filter_applies_before_limit(tmp_path):
    for name in ("gateway-429", "upstream-429"):
        (tmp_path / f"{name}.md").write_text("HTTP 429", encoding="utf8")
    index = Index(tmp_path / "index.sqlite", ExampleEmbedding())
    index.rebuild(tmp_path)

    assert index.search("HTTP 429", mode="lexical", limit=1)[0].document == "gateway-429"
    scoped = index.search("HTTP 429", mode="lexical", limit=1, document="upstream-429")
    assert [hit.document for hit in scoped] == ["upstream-429"]


@pytest.mark.parametrize("mode", ["lexical", "dense", "hybrid"])
def test_document_title_recalls_section_without_changing_citation(tmp_path, mode):
    book = tmp_path / "operations.md"
    book.write_text("# 推理队列\n\n## 排查\n比较入口的请求等待时长。", encoding="utf8")
    expected = chunks_for(book)[1]
    index = Index(tmp_path / "index.sqlite", ExampleEmbedding())
    index.rebuild(tmp_path)

    assert expected in index.search("队列", mode=mode)
    assert expected.text == "## 排查\n比较入口的请求等待时长。"
    assert (expected.start_line, expected.end_line) == (3, 4)


def test_original_index_remains_searchable_until_rebuilt(tmp_path):
    book = tmp_path / "operations.md"
    book.write_text("# 推理队列\n\n## 排查\n比较入口的请求等待时长。", encoding="utf8")
    sections = chunks_for(book)
    db = tmp_path / "index.sqlite"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE settings (identity TEXT NOT NULL)")
        conn.execute("INSERT INTO settings VALUES ('test@1')")
        conn.execute(
            "CREATE TABLE chunks (citation_id TEXT PRIMARY KEY, document TEXT, revision TEXT,"
            " start_line INT, end_line INT, text TEXT, vector TEXT)"
        )
        conn.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (chunk.citation_id, chunk.document, chunk.revision, chunk.start_line,
                 chunk.end_line, chunk.text, vector)
                for chunk, vector in zip(sections, ("[0.0, 1.0]", "[1.0, 0.0]"), strict=True)
            ],
        )

    index = Index(db, ExampleEmbedding())
    assert index.search("队列") == sections[:1]

    index.rebuild(tmp_path)
    assert Index(db, ExampleEmbedding()).search("队列") == sections


def test_deleted_documents_and_old_revision_leave_active_index(tmp_path):
    index, corpus, db = make_index(tmp_path)
    old = index.search("队列", mode="lexical")[0]
    (corpus / "queue.md").write_text("# 队列\n\n推理队列新规。", encoding="utf8")
    (corpus / "429.md").unlink()
    index.rebuild(corpus)
    fresh = Index(db, ExampleEmbedding())
    chunk = fresh.search("队列", mode="lexical")[0]
    assert fresh.search("429", mode="lexical") == []
    assert old.citation_id != chunk.citation_id
    assert (chunk.start_line, chunk.end_line) == (1, 3)


def test_embedding_change_prevents_using_previous_vectors(tmp_path):
    _, _, db = make_index(tmp_path)
    with pytest.raises(IndexError, match="rebuild"):
        Index(db, ExampleEmbedding("test@2")).search("HTTP 429")


def test_partial_embedding_failure_preserves_last_good_index(tmp_path):
    index, corpus, db = make_index(tmp_path)

    class MissingVectors(ExampleEmbedding):
        def embed(self, texts):
            return []

    (corpus / "429.md").unlink()
    with pytest.raises(IndexError, match="count"):
        Index(db, MissingVectors()).rebuild(corpus)
    assert index.search("429", mode="lexical")[0].document == "429"
