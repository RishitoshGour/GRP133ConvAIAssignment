"""SQLite state store: the real implementation of contract C4 (conversation state outside the model).

One row per (customer, session) holds the state as JSON, written after every turn. A new process that opens
the same file continues the conversation: pending confirmation, slots, transcript and rolling summary come
back exactly as saved. Deleted text is overwritten (secure_delete), so a forgotten value does not stay in
free pages of the file.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from pathlib import Path

from servicemate.clock import Clock
from servicemate.core.state import ConversationState, scrub_state
from servicemate.db import repo

SCHEMA = """
CREATE TABLE IF NOT EXISTS session_state (
    customer_id TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    state_json  TEXT NOT NULL,
    turn_index  INTEGER NOT NULL DEFAULT 0,
    updated_at  TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (customer_id, session_id)
);
"""


class SqliteStateStore:
    def __init__(self, path: str | Path, clock: Clock | None = None) -> None:
        self.path = str(path)
        self._clock = clock
        self.conn = repo.connect(path)
        self.conn.execute("PRAGMA secure_delete = ON")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def _stamp(self) -> str:
        return repo.stamp(self._clock.now()) if self._clock else ""

    def load(self, customer_id: str, session_id: str) -> ConversationState:
        row = self.conn.execute(
            "SELECT state_json FROM session_state WHERE customer_id = ? AND session_id = ?",
            (customer_id, session_id),
        ).fetchone()
        if row is None:
            return ConversationState(session_id=session_id, customer_id=customer_id)
        return ConversationState.from_json(row["state_json"])

    def save(self, state: ConversationState) -> None:
        with repo.transaction(self.conn):
            self.conn.execute(
                "INSERT INTO session_state (customer_id, session_id, state_json, turn_index, updated_at) "
                "VALUES (?,?,?,?,?) ON CONFLICT (customer_id, session_id) DO UPDATE SET "
                "state_json = excluded.state_json, turn_index = excluded.turn_index, "
                "updated_at = excluded.updated_at",
                (
                    state.customer_id,
                    state.session_id,
                    state.to_json(),
                    state.turn_index,
                    self._stamp(),
                ),
            )

    def sessions(self, customer_id: str) -> list[ConversationState]:
        """Every saved session of the customer (used by the forget audit)."""
        rows = self.conn.execute(
            "SELECT state_json FROM session_state WHERE customer_id = ? ORDER BY session_id",
            (customer_id,),
        ).fetchall()
        return [ConversationState.from_json(r["state_json"]) for r in rows]

    def scrub_customer(self, customer_id: str, needles: Sequence[str]) -> int:
        changed = 0
        with repo.transaction(self.conn):
            rows = self.conn.execute(
                "SELECT session_id, state_json FROM session_state WHERE customer_id = ?",
                (customer_id,),
            ).fetchall()
            for row in rows:
                state = ConversationState.from_json(row["state_json"])
                if scrub_state(state, needles):
                    self.conn.execute(
                        "UPDATE session_state SET state_json = ? WHERE customer_id = ? AND session_id = ?",
                        (state.to_json(), customer_id, row["session_id"]),
                    )
                    changed += 1
        if changed:
            self.checkpoint()
        return changed

    def checkpoint(self) -> None:
        """Move the write-ahead log into the main file and truncate it, so old text is not left in it."""
        try:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        except sqlite3.OperationalError:
            pass  # a reader holds the log; the next checkpoint will clear it
