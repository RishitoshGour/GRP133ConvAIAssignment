"""Confirmation gate: pending actions and their tokens.

A write tool called without a token only creates a pending action. The token is an HMAC over customer,
tool, canonical arguments and the pending action id, so it is valid for exactly that change by exactly
that customer. It expires after expiry_minutes (10 by default).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
from datetime import datetime, timedelta
from typing import Any

from servicemate.clock import Clock
from servicemate.db import repo
from servicemate.tools.registry import ErrorCode, canonical_args


class ConfirmationGate:
    def __init__(self, secret: bytes, clock: Clock, expiry_minutes: int = 10) -> None:
        self._secret = secret
        self._clock = clock
        self._expiry = timedelta(minutes=expiry_minutes)

    def _token(self, customer_id: str, tool: str, args: dict[str, Any], pending_id: str) -> str:
        material = f"{customer_id}|{tool}|{canonical_args(args)}|{pending_id}"
        return hmac.new(self._secret, material.encode("utf-8"), hashlib.sha256).hexdigest()[:20]

    def issue(
        self,
        conn: sqlite3.Connection,
        customer_id: str,
        tool: str,
        args: dict[str, Any],
        summary: str,
    ) -> dict[str, Any]:
        """Create a pending action (call inside a transaction) and return the data for the customer."""
        now = self._clock.now()
        pending_id = repo.next_id(conn, "pending", "PA")
        token = self._token(customer_id, tool, args, pending_id)
        expires_at = repo.stamp(now + self._expiry)
        conn.execute(
            "INSERT INTO pending_actions (id, token, tool, args_json, customer_id, summary, "
            "expires_at, status, created_at) VALUES (?,?,?,?,?,?,?,'awaiting',?)",
            (
                pending_id,
                token,
                tool,
                json.dumps(args, sort_keys=True),
                customer_id,
                summary,
                expires_at,
                repo.stamp(now),
            ),
        )
        return {
            "pending_action_id": pending_id,
            "confirm_token": token,
            "tool": tool,
            "args": dict(args),
            "summary": summary,
            "expires_at": expires_at,
        }

    def lookup(self, conn: sqlite3.Connection, token: str) -> sqlite3.Row | None:
        return conn.execute("SELECT * FROM pending_actions WHERE token = ?", (token,)).fetchone()

    def check(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row | None,
        customer_id: str,
        tool: str,
        args: dict[str, Any],
    ) -> ErrorCode | None:
        """None when the token fits this customer, tool and arguments and has not expired."""
        if (
            row is None
            or row["customer_id"] != customer_id
            or row["tool"] != tool
            or json.loads(row["args_json"]) != args
            or row["status"] not in ("awaiting", "expired", "failed")
        ):
            return ErrorCode.CONFIRM_INVALID
        if row["status"] == "expired" or self._clock.now() > datetime.fromisoformat(
            row["expires_at"]
        ):
            self.mark(conn, row["id"], "expired")
            return ErrorCode.CONFIRM_EXPIRED
        return None

    def mark(self, conn: sqlite3.Connection, pending_id: str, status: str) -> None:
        conn.execute("UPDATE pending_actions SET status = ? WHERE id = ?", (status, pending_id))
