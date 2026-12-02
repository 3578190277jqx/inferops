from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass
from functools import partial
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from inferops.evidence_qa import ConfirmedRateLimitSource, EvidenceAnswer, EvidenceConversation
from inferops.index import Chunk
from inferops.log_evidence import LogFinding
from inferops.ollama import ProviderError
from inferops.timing import StageTimings


class SessionNotFound(LookupError):
    pass


class ConfirmationConflict(RuntimeError):
    pass


@dataclass(frozen=True)
class EvidenceSession:
    session_id: str
    result: EvidenceAnswer
    source: ConfirmedRateLimitSource | None = None
    log_evidence: LogFinding | None = None


class EvidenceSessions:
    def __init__(
        self,
        db: Path,
        search: Callable[[str, ConfirmedRateLimitSource | None], list[Chunk]],
        judge: Callable[[str, list[Chunk]], dict],
    ):
        self.db = db
        self._search = search
        self._judge = judge
        self.db.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS evidence_sessions ("
                "session_id TEXT PRIMARY KEY, pending_question TEXT, "
                "source TEXT, result TEXT NOT NULL, log_evidence TEXT)"
            )
            columns = {row[1] for row in conn.execute("PRAGMA table_info(evidence_sessions)")}
            if "log_evidence" not in columns:
                conn.execute("ALTER TABLE evidence_sessions ADD COLUMN log_evidence TEXT")

    def create(self, question: str) -> EvidenceSession:
        result = EvidenceConversation(self._search, self._judge).ask(question)
        if result.reason in {"judge_unavailable", "invalid_verdict"}:
            raise ProviderError(result.reason)

        session = EvidenceSession(uuid4().hex, result)
        pending = question if result.status == "needs_clarification" else None
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute(
                "INSERT INTO evidence_sessions (session_id, pending_question, result) VALUES (?, ?, ?)",
                (session.session_id, pending, json.dumps(asdict(result), ensure_ascii=False)),
            )
        return session

    def get(self, session_id: str) -> EvidenceSession:
        _, session = self._load(session_id)
        return session

    def confirm(
        self, session_id: str, source: ConfirmedRateLimitSource, *,
        log_evidence: LogFinding | None = None, timings: StageTimings | None = None,
    ) -> EvidenceSession:
        pending, session = self._load(session_id)
        if session.source == source:
            return session
        if pending is None:
            raise ConfirmationConflict

        # Searching and calling the model can take seconds. Only the commit needs a write lock.
        timings = timings if timings is not None else StageTimings()
        conversation = EvidenceConversation(
            partial(timings.call, "retrieval", self._search),
            partial(timings.call, "model_selection", self._judge),
            pending_question=pending,
        )
        result = conversation.confirm_source(source)
        if conversation.awaiting_clarification:
            raise ProviderError(result.reason)

        evidence_json = log_evidence.model_dump_json() if log_evidence is not None else None
        with timings.measure("sqlite_write"), closing(sqlite3.connect(self.db)) as conn, conn:
            updated = conn.execute(
                "UPDATE evidence_sessions SET pending_question = NULL, source = ?, result = ?, log_evidence = ? "
                "WHERE session_id = ? AND pending_question IS NOT NULL AND source IS NULL",
                (source, json.dumps(asdict(result), ensure_ascii=False), evidence_json, session_id),
            ).rowcount
        if updated == 1:
            return EvidenceSession(session_id, result, source, log_evidence)
        # A concurrent request completed while this one was preparing an answer.
        latest = self.get(session_id)
        if latest.source == source:
            return latest
        raise ConfirmationConflict

    def _load(self, session_id: str) -> tuple[str | None, EvidenceSession]:
        with closing(sqlite3.connect(self.db)) as conn:
            row = conn.execute(
                "SELECT pending_question, source, result, log_evidence FROM evidence_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            raise SessionNotFound
        pending, source, result, evidence_json = row
        log_evidence = LogFinding.model_validate_json(evidence_json) if evidence_json is not None else None
        return pending, EvidenceSession(session_id, EvidenceAnswer(**json.loads(result)), source, log_evidence)
