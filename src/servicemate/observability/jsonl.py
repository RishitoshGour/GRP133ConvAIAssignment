"""The audit log writer (contract C3): append-only JSON lines with redaction and hashed customer ids.

One JSON object per line. Every record gets

  seq          the number of the record in this file (0, 1, 2, ...)
  ts_wall      wall-clock time, UTC, ISO 8601
  ts_sim       the simulated date and time (the clock of the session)
  event_type   one of EVENT_TYPES
  + meta       fixed fields of the run (git_commit, config_hash, batch, ...) on every line
  + fields     what the emitter passed; `customer_id` becomes `customer_hash`, and the free-text fields of
               REDACTED_FIELDS are redacted before they reach the disk (free_text="off" keeps no text at all,
               only its length and a salted hash: the final-run option when nothing personal may be kept)

The file is opened for appending and every line is flushed at once, so a crash loses at most the line that
was being written and nothing already written is ever rewritten. `observability/manifest.py` adds the sha256
manifest that makes later edits visible.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from servicemate.clock import Clock
from servicemate.observability.logger import EVENT_TYPES, REDACTED_FIELDS, AuditLogger
from servicemate.observability.redact import Redactor

SALT_ENV = "SERVICEMATE_LOG_SALT"
FREE_TEXT_MODES = ("redacted", "off")
OFF_FIELDS = (
    "text",
    "reply",
    "user_text",
    "thought",
    "drafted",
)  # replaced by length and hash when off


def customer_hash(customer_id: str, salt: str) -> str:
    """The first 12 hex characters of sha256(salt, customer id): stable inside one salt, not reversible."""
    return hashlib.sha256(f"{salt}:{customer_id}".encode()).hexdigest()[:12]


class JsonlLogger:
    """Writes events to one JSON-lines file. Thread safe; append only."""

    def __init__(
        self,
        path: str | Path,
        *,
        clock: Clock | None = None,
        salt: str | None = None,
        redactor: Redactor | None = None,
        meta: dict[str, Any] | None = None,
        exclusive: bool = False,
        free_text: str = "redacted",
    ) -> None:
        if free_text not in FREE_TEXT_MODES:
            raise ValueError(f"free_text must be one of {FREE_TEXT_MODES}, not {free_text!r}")
        self.free_text = free_text
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if exclusive and self.path.exists():
            raise FileExistsError(f"{self.path} exists; a final-run log is never appended to")
        self._file = open(self.path, "a", encoding="ascii", newline="\n")  # noqa: SIM115
        self._lock = threading.Lock()
        self._seq = self._count_lines()
        self._clock = clock
        env_salt = os.environ.get(SALT_ENV, "")
        self.salt_source = "argument" if salt is not None else ("env" if env_salt else "random")
        self._salt = salt if salt is not None else (env_salt or secrets.token_hex(8))
        self._redactor = redactor or Redactor.default()
        self._meta = dict(meta or {})

    def _count_lines(self) -> int:
        try:
            with open(self.path, "rb") as handle:
                return sum(1 for _ in handle)
        except OSError:
            return 0

    def use_clock(self, clock: Clock) -> None:
        """The simulated clock of the process that writes from now on (a session is a new process)."""
        self._clock = clock

    def set_meta(self, **meta: Any) -> None:
        self._meta.update(meta)

    def event(self, event_type: str, **fields: Any) -> None:
        if event_type not in EVENT_TYPES:
            raise ValueError(f"unknown event type {event_type!r}; use one of {EVENT_TYPES}")
        with self._lock:
            record: dict[str, Any] = {
                "seq": self._seq,
                "ts_wall": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "ts_sim": self._clock.now().isoformat(timespec="seconds") if self._clock else "",
                "event_type": event_type,
            }
            record.update(self._meta)
            for key, value in fields.items():
                if key == "customer_id":
                    record["customer_hash"] = customer_hash(str(value), self._salt)
                    continue
                record[key] = self._clean(key, value)
            line = json.dumps(record, ensure_ascii=True, separators=(",", ":"), default=str)
            self._file.write(line + "\n")
            self._file.flush()
            self._seq += 1

    def _clean(self, key: str, value: Any) -> Any:
        if key not in REDACTED_FIELDS:
            return value
        if self.free_text == "off" and key in OFF_FIELDS and isinstance(value, str):
            digest = hashlib.sha256((self._salt + value).encode()).hexdigest()[:8]
            return f"[{len(value)} chars sha256:{digest}]"
        return self._redactor.value(value)

    def close(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.flush()
                self._file.close()

    def __enter__(self) -> JsonlLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class TeeLogger:
    """Sends every event to several loggers; `events` and `of_type` come from the first list logger."""

    def __init__(self, *loggers: AuditLogger) -> None:
        self.loggers = loggers

    def _list_logger(self) -> Any:
        return next((lg for lg in self.loggers if hasattr(lg, "events")), None)

    @property
    def events(self) -> list[dict[str, Any]]:
        found = self._list_logger()
        return found.events if found is not None else []

    def of_type(self, event_type: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["event_type"] == event_type]

    def event(self, event_type: str, **fields: Any) -> None:
        for logger in self.loggers:
            logger.event(event_type, **fields)

    def close(self) -> None:
        for logger in self.loggers:
            closer = getattr(logger, "close", None)
            if callable(closer):
                closer()


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """All records of a JSON-lines log; a line that is not a JSON object is an error with its number."""
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: not valid JSON ({exc})") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{number}: a record must be a JSON object")
            records.append(obj)
    return records
