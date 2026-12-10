"""Idempotency: a confirmed write runs once, and presenting the same confirmation again returns the stored result.

The key is the sha256 of customer, tool, canonical arguments and confirmation token, so a second yes, a
retry after a timeout and a repeat after a restart all find the first result instead of writing again.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime
from typing import Any

from servicemate.db.repo import stamp
from servicemate.tools.registry import canonical_args


def idempotency_key(customer_id: str, tool: str, args: dict[str, Any], token: str) -> str:
    material = "|".join((customer_id, tool, canonical_args(args), token))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def find(conn: sqlite3.Connection, key: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT result_json FROM idempotency WHERE idem_key = ?", (key,)).fetchone()
    return json.loads(row["result_json"]) if row else None


def record(
    conn: sqlite3.Connection,
    key: str,
    customer_id: str,
    tool: str,
    data: dict[str, Any],
    now: datetime,
) -> None:
    conn.execute(
        "INSERT INTO idempotency (idem_key, customer_id, tool, result_json, created_at) "
        "VALUES (?,?,?,?,?)",
        (key, customer_id, tool, json.dumps(data, sort_keys=True), stamp(now)),
    )
