"""Forget audit (Task 4(c)): after a forget request, look for the forgotten values in every store.

The checks, each with its own line in the result:
  memory      the facts and the pending proposals no longer contain the removed facts
  sessions    no saved session of the customer mentions a removed value (transcript, rolling summary, slots,
              proposals): the derived copies of the memory
  files       the database files do not hold more copies of a value than the live rows do; a larger count means
              deleted text is still lying in free pages or in the write-ahead log
  logs        the log files contain no removed value (the log keeps the fact key only)

Business records (bookings) are not memory: they stay, and the reply to the customer says so.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from servicemate.core.state import find_mentions
from servicemate.core.summary import NOT_NAMES
from servicemate.memory.store import Fact, MemoryStore

CHUNK = 1 << 20
_CAPITALISED = re.compile(r"\b[A-Z][a-z]{2,}\b")
_TOKEN = re.compile(r"[\w:-]{4,}")


def forget_needles(facts: Sequence[Fact]) -> list[str]:
    """The strings that must disappear from every derived copy when these facts are forgotten.

    The stored value itself, and the words that identify it: names and dates or ids with digits. The customer
    rarely repeats the stored value word for word ("I prefer mornings with Asha" against "morning slots with
    groomer Asha"), so transcript lines and summaries are matched on those words too. The price of this is
    that a line which only mentions the same name is removed as well.
    """
    needles: list[str] = []
    for fact in facts:
        if not fact.value or not fact.value.strip():
            continue
        needles.append(fact.value)
        needles += [w for w in _CAPITALISED.findall(fact.value) if w not in NOT_NAMES]
        needles += [t for t in _TOKEN.findall(fact.value) if any(c.isdigit() for c in t)]
    return list(dict.fromkeys(needles))


@dataclass
class AuditResult:
    ok: bool
    residue: list[str] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)


def count_in_file(path: Path, needle: bytes) -> int:
    """Occurrences of needle in the file, counted in chunks that overlap by len(needle) - 1 bytes."""
    if not needle or not path.exists():
        return 0
    keep = len(needle) - 1
    total, tail = 0, b""
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            data = tail + block
            total += data.count(needle)
            tail = data[-keep:] if keep else b""
    return total


def live_text(path: Path) -> str:
    """Every text value of every table of the database, joined: what the live rows hold."""
    conn = sqlite3.connect(str(path), timeout=3)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        parts: list[str] = []
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        ]
        for table in tables:
            columns = [
                r[1]
                for r in conn.execute(f'PRAGMA table_info("{table}")')
                if "CHAR" in (r[2] or "").upper() or "TEXT" in (r[2] or "").upper()
            ]
            for column in columns:
                for (value,) in conn.execute(f'SELECT "{column}" FROM "{table}"'):
                    if value is not None:
                        parts.append(str(value))
        return "\n".join(parts)
    finally:
        conn.close()


class ForgetAuditor:
    def __init__(
        self,
        memory: MemoryStore,
        states: Any = None,
        *,
        files: Sequence[str | Path] = (),
        logs: Sequence[str | Path] = (),
    ) -> None:
        self._memory = memory
        self._states = states
        found = [getattr(memory, "path", None), getattr(states, "path", None), *files]
        self._files = list(dict.fromkeys(Path(p) for p in found if p and str(p) != ":memory:"))
        self._logs = [Path(p) for p in logs]

    def scan(self, customer_id: str, removed: Sequence[Fact]) -> AuditResult:
        result = AuditResult(ok=True)
        needles = forget_needles(removed)
        if not removed:
            return result

        # 1. the memory store itself
        result.checked.append("memory")
        gone = {f.fact_id for f in removed}
        same = {(f.pet_id, f.key, f.value) for f in removed}
        for fact in self._memory.list_all(customer_id):
            if fact.fact_id in gone or (fact.pet_id, fact.key, fact.value) in same:
                result.residue.append(f"memory: fact {fact.key} is still stored")
        candidates = getattr(self._memory, "candidates", None)
        if callable(candidates):
            for candidate in candidates(customer_id):
                if (candidate.fact.pet_id, candidate.fact.key, candidate.fact.value) in same:
                    result.residue.append(
                        f"memory: a proposal for {candidate.fact.key} is still stored"
                    )

        # 2. the derived copies in the saved sessions
        sessions = getattr(self._states, "sessions", None)
        if callable(sessions):
            result.checked.append("sessions")
            for state in sessions(customer_id):
                for where in find_mentions(state, needles):
                    result.residue.append(f"session {state.session_id}: {where}")

        # 3. the database files
        for path in self._files:
            result.checked.append(f"file {path.name}")
            result.residue.extend(self._file_residue(path, needles))

        # 4. the logs
        for path in self._logs:
            result.checked.append(f"log {path.name}")
            if path.exists():
                text = path.read_text(encoding="utf-8", errors="replace").lower()
                for needle in needles:
                    if needle.lower() in text:
                        result.residue.append(f"log {path.name}: contains a forgotten value")
        result.ok = not result.residue
        return result

    def _file_residue(self, path: Path, needles: Sequence[str]) -> list[str]:
        if not path.exists():
            return []
        live = live_text(path)  # also checkpoints the log into the main file
        problems = []
        for needle in dict.fromkeys(needles):
            raw = count_in_file(path, needle.encode("utf-8")) + count_in_file(
                Path(f"{path}-wal"), needle.encode("utf-8")
            )
            if raw > live.count(needle):
                problems.append(
                    f"file {path.name}: {raw - live.count(needle)} copy(ies) of a forgotten value "
                    "outside the live rows"
                )
        return problems
