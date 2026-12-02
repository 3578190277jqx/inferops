from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Protocol


class IndexError(RuntimeError):
    """Index needs rebuilding or could not be used."""


class Embedding(Protocol):
    identity: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class Chunk:
    document: str
    revision: str
    start_line: int
    end_line: int
    text: str
    citation_id: str


def chunks_for(path: Path) -> list[Chunk]:
    _, chunks = _read_document(path)
    return chunks


def _read_document(path: Path) -> tuple[str, list[Chunk]]:
    raw = path.read_bytes()
    revision = sha256(raw).hexdigest()
    lines = raw.decode("utf-8-sig").splitlines()
    first_line = next((line for line in lines if line.strip()), "")
    title = first_line.strip() if re.match(r"^#\s+\S", first_line) else ""
    groups: list[tuple[int, int, str]] = []
    start, group = 1, []
    for number, line in enumerate(lines, 1):
        if group and (re.match(r"^#{1,6}\s+", line) or len("\n".join(group)) + len(line) + 1 > 700):
            groups.append((start, number - 1, "\n".join(group).strip()))
            start, group = number, []
        group.append(line)
    if group:
        groups.append((start, start + len(group) - 1, "\n".join(group).strip()))
    chunks = []
    for start, end, text in groups:
        for offset in range(0, len(text), 700):
            citation = f"{path.stem}@{revision[:12]}:L{start}-{end}"
            if len(text) > 700:
                citation += f":P{offset // 700 + 1}"
            chunks.append(Chunk(path.stem, revision, start, end, text[offset:offset + 700], citation))
    return title, chunks


def terms(text: str) -> list[str]:
    result = re.findall(r"[a-z0-9]+", text.casefold())
    for span in re.findall(r"[\u3400-\u9fff]+", text):
        result.extend(span[i:i + 2] for i in range(max(1, len(span) - 1)))
    return result


def unit(vector: list[float]) -> list[float]:
    norm = math.sqrt(math.fsum(value * value for value in vector))
    if not math.isfinite(norm) or norm <= 0:
        raise IndexError("embedding norm must be positive and finite")
    return [value / norm for value in vector]


class Index:
    def __init__(self, db: Path, embedding: Embedding):
        self.db = db
        self.embedding = embedding
        self.db.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("CREATE TABLE IF NOT EXISTS settings (identity TEXT NOT NULL)")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS chunks "
                "(citation_id TEXT PRIMARY KEY, document TEXT, revision TEXT, start_line INT, "
                "end_line INT, text TEXT, vector TEXT, search_text TEXT)"
            )
            columns = {row[1] for row in conn.execute("PRAGMA table_info(chunks)")}
            if "search_text" not in columns:
                conn.execute("ALTER TABLE chunks ADD COLUMN search_text TEXT")

    def rebuild(self, corpus: Path) -> dict:
        if not corpus.is_dir():
            raise IndexError("corpus directory is missing")
        entries: list[tuple[Chunk, str]] = []
        for path in sorted(corpus.glob("*.md")):
            title, chunks = _read_document(path)
            for chunk in chunks:
                text = chunk.text
                if title and text.partition("\n")[0].strip() != title:
                    text = f"{title}\n\n{text}"
                entries.append((chunk, text))
        vectors = []
        for offset in range(0, len(entries), 16):
            batch = entries[offset:offset + 16]
            values = self.embedding.embed([text for _, text in batch])
            if len(values) != len(batch):
                raise IndexError("embedding count does not match chunk count")
            vectors.extend(unit(value) for value in values)
        if len({len(value) for value in vectors}) > 1:
            raise IndexError("embedding dimensions changed within rebuild")
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM settings")
            conn.execute("INSERT INTO settings VALUES (?)", (self.embedding.identity,))
            conn.executemany(
                "INSERT INTO chunks (citation_id, document, revision, start_line, end_line, text, vector, "
                "search_text) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (chunk.citation_id, chunk.document, chunk.revision, chunk.start_line,
                     chunk.end_line, chunk.text, json.dumps(vector), search_text)
                    for (chunk, search_text), vector in zip(entries, vectors, strict=True)
                ],
            )
        return {"documents": len({chunk.document for chunk, _ in entries}), "chunks": len(entries),
                "embedding": self.embedding.identity}

    def get_chunk(self, citation_id: str) -> Chunk | None:
        with closing(sqlite3.connect(self.db)) as conn:
            row = conn.execute(
                "SELECT document, revision, start_line, end_line, text, citation_id "
                "FROM chunks WHERE citation_id = ?", (citation_id,),
            ).fetchone()
        return Chunk(*row) if row is not None else None

    def search(
        self, query: str, mode: str = "hybrid", limit: int = 5, *, document: str | None = None,
    ) -> list[Chunk]:
        if mode not in {"lexical", "dense", "hybrid"} or not 1 <= limit <= 20 or not query.strip():
            raise ValueError("invalid search mode, limit or query")
        with closing(sqlite3.connect(self.db, isolation_level=None)) as conn:
            conn.execute("BEGIN")
            identity = conn.execute("SELECT identity FROM settings").fetchone()
            select_chunks = (
                "SELECT document, revision, start_line, end_line, text, citation_id,"
                " COALESCE(search_text, text), vector FROM chunks"
            )
            if document is None:
                rows = conn.execute(select_chunks).fetchall()
            else:
                rows = conn.execute(select_chunks + " WHERE document = ?", (document,)).fetchall()
        if identity is None or (mode != "lexical" and identity[0] != self.embedding.identity):
            raise IndexError("rebuild index for this embedding identity")
        chunks = [Chunk(*row[:-2]) for row in rows]
        if not chunks:
            return []
        scores: Counter[int] = Counter()
        rankings = []
        if mode in {"lexical", "hybrid"}:
            tokens = set(terms(query))
            corpus_terms = [set(terms(row[-2])) for row in rows]
            frequency = Counter(term for row in corpus_terms for term in row & tokens)
            lexical = {
                i: sum(math.log((len(chunks) + 1) / (frequency[term] + 0.5)) for term in row & tokens)
                for i, row in enumerate(corpus_terms)
            }
            rankings.append([i for i in sorted(lexical, key=lexical.get, reverse=True) if lexical[i] > 0])
        if mode in {"dense", "hybrid"}:
            values = self.embedding.embed([query])
            if len(values) != 1:
                raise IndexError("embedding count does not match one query")
            vector = unit(values[0])
            dense = {}
            for i, row in enumerate(rows):
                stored = json.loads(row[-1])
                if len(stored) != len(vector):
                    raise IndexError("embedding dimensions differ, rebuild index")
                dense[i] = math.fsum(a * b for a, b in zip(vector, stored, strict=True))
            rankings.append([i for i in sorted(dense, key=dense.get, reverse=True) if dense[i] >= 0.42])
        for rank in rankings:
            for position, index in enumerate(rank, 1):
                scores[index] += 1 / (10 + position)
        return [chunks[i] for i, _ in scores.most_common(limit)]
