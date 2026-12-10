"""SQLite memory store: the real implementation of contract C2 (consented facts per customer).

Tables: memory_facts (one row per fact, upsert on customer, pet and key), memory_candidates (proposals that
wait for the customer's yes, kept across restarts) and memory_index (embedding vectors, only for the
embedding ranker). Nothing is stored before consent. Forgetting deletes the rows, the proposals and the
index entries in one transaction, with secure_delete on and a checkpoint of the log, so no copy stays in
the file. The audit that scans every store is in memory/forget.py.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from servicemate.clock import Clock
from servicemate.db import repo
from servicemate.llm.tokens import HeuristicCounter, TokenCounter
from servicemate.memory.ranking import (
    Embedder,
    EmbeddingRanker,
    HybridRanker,
    Ranker,
    ScoredFact,
    fact_text,
)
from servicemate.memory.store import Candidate, Fact, ForgetReport, Selector

KINDS = ("semantic", "pet", "episodic")
MAX_VALUE_CHARS = 240

SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_facts (
    fact_id        TEXT PRIMARY KEY,
    customer_id    TEXT NOT NULL,
    pet_id         TEXT,
    kind           TEXT NOT NULL CHECK (kind IN ('semantic', 'pet', 'episodic')),
    key            TEXT NOT NULL,
    value          TEXT NOT NULL,
    source_session TEXT NOT NULL DEFAULT '',
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    importance     REAL NOT NULL DEFAULT 0.5 CHECK (importance BETWEEN 0 AND 1),
    consent_at     TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_fact_key ON memory_facts (customer_id, COALESCE(pet_id, ''), key);
CREATE INDEX IF NOT EXISTS ix_fact_customer ON memory_facts (customer_id);

CREATE TABLE IF NOT EXISTS memory_candidates (
    candidate_id TEXT PRIMARY KEY,
    customer_id  TEXT NOT NULL,
    fact_json    TEXT NOT NULL,
    question     TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_index (
    fact_id     TEXT PRIMARY KEY REFERENCES memory_facts (fact_id) ON DELETE CASCADE,
    customer_id TEXT NOT NULL,
    model       TEXT NOT NULL,
    vector_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_counters (
    name  TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);
"""


def _clean(fact: Fact, customer_id: str) -> Fact:
    """Normalise what the model proposed: the key, the kind, the importance and the length of the value."""
    key = "_".join(str(fact.key).strip().lower().split())
    value = " ".join(str(fact.value).split())
    if not key or not value:
        raise ValueError("a memory fact needs a key and a value")
    return Fact(
        fact_id="",
        customer_id=customer_id,
        kind=fact.kind if fact.kind in KINDS else "semantic",
        key=key,
        value=value[:MAX_VALUE_CHARS],
        pet_id=fact.pet_id or None,
        source_session=fact.source_session,
        importance=min(1.0, max(0.0, float(fact.importance))),
    )


def _row_fact(row: sqlite3.Row) -> Fact:
    return Fact(
        fact_id=row["fact_id"],
        customer_id=row["customer_id"],
        kind=row["kind"],
        key=row["key"],
        value=row["value"],
        pet_id=row["pet_id"],
        source_session=row["source_session"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        importance=row["importance"],
        consent_at=row["consent_at"],
    )


class SqliteMemoryStore:
    def __init__(
        self,
        path: str | Path,
        clock: Clock | None = None,
        counter: TokenCounter | None = None,
        *,
        ranker: Ranker | None = None,
        top_k: int = 5,
        min_relevance: float = 0.0,
    ) -> None:
        self.path = str(path)
        self._clock = clock
        self._counter = counter or HeuristicCounter()
        self.ranker: Ranker = ranker or HybridRanker()
        self.top_k = top_k
        self.min_relevance = min_relevance
        self.last_ranking: list[ScoredFact] = (
            []
        )  # what the last retrieve() saw, for the experiments
        self.conn = repo.connect(path)
        self.conn.execute("PRAGMA secure_delete = ON")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    # -- helpers ------------------------------------------------------------------------------
    def _stamp(self) -> str:
        return repo.stamp(self._clock.now()) if self._clock else ""

    def _next(self, prefix: str) -> str:
        name = {"f": "fact", "c": "candidate"}[prefix]
        self.conn.execute(
            "INSERT OR IGNORE INTO memory_counters (name, value) VALUES (?, 0)", (name,)
        )
        self.conn.execute("UPDATE memory_counters SET value = value + 1 WHERE name = ?", (name,))
        value = self.conn.execute(
            "SELECT value FROM memory_counters WHERE name = ?", (name,)
        ).fetchone()["value"]
        return f"{prefix}{value}"

    def _embedder(self) -> Embedder | None:
        return self.ranker.embedder if isinstance(self.ranker, EmbeddingRanker) else None

    def _index(self, fact: Fact) -> None:
        embedder = self._embedder()
        if embedder is None:
            return
        vector = embedder.embed([fact_text(fact)])[0]
        self.conn.execute(
            "INSERT INTO memory_index (fact_id, customer_id, model, vector_json) VALUES (?,?,?,?) "
            "ON CONFLICT (fact_id) DO UPDATE SET model = excluded.model, vector_json = excluded.vector_json",
            (fact.fact_id, fact.customer_id, embedder.name, json.dumps(vector)),
        )

    def _vectors(self, customer_id: str) -> dict[str, list[float]]:
        embedder = self._embedder()
        if embedder is None:
            return {}
        rows = self.conn.execute(
            "SELECT fact_id, vector_json FROM memory_index WHERE customer_id = ? AND model = ?",
            (customer_id, embedder.name),
        ).fetchall()
        return {r["fact_id"]: json.loads(r["vector_json"]) for r in rows}

    # -- contract C2 -----------------------------------------------------------------------------
    def propose(self, customer_id: str, fact: Fact) -> Candidate:
        fact = _clean(fact, customer_id)
        with repo.transaction(self.conn):
            candidate = Candidate(
                self._next("c"), customer_id, fact, question=f"Shall I remember: {fact.describe()}?"
            )
            self.conn.execute(
                "INSERT INTO memory_candidates (candidate_id, customer_id, fact_json, question, created_at) "
                "VALUES (?,?,?,?,?)",
                (
                    candidate.candidate_id,
                    customer_id,
                    json.dumps(fact.to_dict(), sort_keys=True),
                    candidate.question,
                    self._stamp(),
                ),
            )
        return candidate

    def save(self, candidate_id: str) -> Fact:
        with repo.transaction(self.conn):
            row = self.conn.execute(
                "SELECT * FROM memory_candidates WHERE candidate_id = ?", (candidate_id,)
            ).fetchone()
            if row is None:
                raise KeyError(candidate_id)
            fact = Fact.from_dict(json.loads(row["fact_json"]))
            now = self._stamp()
            existing = self.conn.execute(
                "SELECT fact_id FROM memory_facts WHERE customer_id = ? AND COALESCE(pet_id, '') = ? AND key = ?",
                (fact.customer_id, fact.pet_id or "", fact.key),
            ).fetchone()
            if existing:  # a changed fact replaces the old value
                fact_id = existing["fact_id"]
                self.conn.execute(
                    "UPDATE memory_facts SET value = ?, kind = ?, importance = ?, source_session = ?, "
                    "updated_at = ?, consent_at = ? WHERE fact_id = ?",
                    (
                        fact.value,
                        fact.kind,
                        fact.importance,
                        fact.source_session,
                        now,
                        now,
                        fact_id,
                    ),
                )
            else:
                fact_id = self._next("f")
                self.conn.execute(
                    "INSERT INTO memory_facts (fact_id, customer_id, pet_id, kind, key, value, "
                    "source_session, created_at, updated_at, importance, consent_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        fact_id,
                        fact.customer_id,
                        fact.pet_id,
                        fact.kind,
                        fact.key,
                        fact.value,
                        fact.source_session,
                        now,
                        now,
                        fact.importance,
                        now,
                    ),
                )
            self.conn.execute(
                "DELETE FROM memory_candidates WHERE candidate_id = ?", (candidate_id,)
            )
            saved = _row_fact(
                self.conn.execute(
                    "SELECT * FROM memory_facts WHERE fact_id = ?", (fact_id,)
                ).fetchone()
            )
            self._index(saved)
        return saved

    def discard(self, candidate_id: str) -> None:
        with repo.transaction(self.conn):
            self.conn.execute(
                "DELETE FROM memory_candidates WHERE candidate_id = ?", (candidate_id,)
            )

    def candidates(self, customer_id: str) -> list[Candidate]:
        """Proposals that wait for the customer's answer (used by the forget audit)."""
        rows = self.conn.execute(
            "SELECT * FROM memory_candidates WHERE customer_id = ? ORDER BY candidate_id",
            (customer_id,),
        ).fetchall()
        return [
            Candidate(
                r["candidate_id"],
                r["customer_id"],
                Fact.from_dict(json.loads(r["fact_json"])),
                r["question"],
            )
            for r in rows
        ]

    def list_all(self, customer_id: str) -> list[Fact]:
        rows = self.conn.execute(
            "SELECT * FROM memory_facts WHERE customer_id = ? ORDER BY COALESCE(pet_id, ''), key",
            (customer_id,),
        ).fetchall()
        return [_row_fact(r) for r in rows]

    def retrieve(self, customer_id: str, query: str, budget_tokens: int) -> list[Fact]:
        """The best facts for the question that fit the token budget, at most top_k, best first."""
        facts = self.list_all(customer_id)
        if not facts or budget_tokens <= 0:
            self.last_ranking = []
            return []
        now = self._clock.now() if self._clock else None
        ranked = self.ranker.rank(facts, query, now, self._vectors(customer_id))
        self.last_ranking = ranked
        chosen: list[Fact] = []
        used = 0
        for scored in ranked:
            if len(chosen) >= self.top_k or scored.relevance < self.min_relevance:
                break
            cost = self._counter.count(scored.fact.describe())
            if used + cost > budget_tokens:
                break  # the chosen facts stay a prefix of the ranking: lowest score is cut first
            chosen.append(scored.fact)
            used += cost
        return chosen

    def forget(self, customer_id: str, selector: Selector) -> ForgetReport:
        index_cleared = 0
        with repo.transaction(self.conn):
            doomed = [f for f in self.list_all(customer_id) if selector.matches(f)]
            ids = [f.fact_id for f in doomed]
            for fact_id in ids:
                index_cleared += self.conn.execute(
                    "SELECT COUNT(*) AS n FROM memory_index WHERE fact_id = ?", (fact_id,)
                ).fetchone()["n"]
                self.conn.execute("DELETE FROM memory_index WHERE fact_id = ?", (fact_id,))
                self.conn.execute("DELETE FROM memory_facts WHERE fact_id = ?", (fact_id,))
            candidates_cleared = 0
            for row in self.conn.execute(
                "SELECT candidate_id, fact_json FROM memory_candidates WHERE customer_id = ?",
                (customer_id,),
            ).fetchall():
                if selector.matches(Fact.from_dict(json.loads(row["fact_json"]))):
                    self.conn.execute(
                        "DELETE FROM memory_candidates WHERE candidate_id = ?",
                        (row["candidate_id"],),
                    )
                    candidates_cleared += 1
        self.checkpoint()
        residue = [f for f in self.list_all(customer_id) if selector.matches(f)]
        notes = [f"{len(residue)} matching fact(s) are still stored"] if residue else []
        return ForgetReport(
            removed=len(doomed),
            derived_cleared={"index": index_cleared, "candidates": candidates_cleared},
            audit_ok=not residue,
            notes=notes,
        )

    def checkpoint(self) -> None:
        """Move the write-ahead log into the main file and truncate it, so old text is not left in it."""
        try:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        except sqlite3.OperationalError:
            pass  # a reader holds the log; the next checkpoint will clear it
