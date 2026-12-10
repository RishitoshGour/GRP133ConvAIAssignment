"""Grooming tools on SQLite: the real implementation of contract C1 (ToolRegistry).

Read tools answer from the database. Write tools are two-phase: a call without confirm_token validates and
creates a pending action; a call with the matching token re-validates inside one BEGIN IMMEDIATE
transaction, executes, and stores the result under an idempotency key, so a repeat never writes twice.
Business rules are in docs/business_rules.md.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any, Optional

from servicemate.clock import Clock
from servicemate.db import repo
from servicemate.db.catalog import (
    CLOSED_WEEKDAY,
    CLOSING_HOUR,
    CURRENCY,
    OPENING_HOURS,
    end_time,
    pretty_day,
)
from servicemate.db.seed import open_database
from servicemate.tools import idempotency
from servicemate.tools.confirm import ConfirmationGate
from servicemate.tools.registry import (
    BOOKING_STATUSES,
    PET_SIZES,
    TIME_WINDOWS,
    CallContext,
    ErrorCode,
    ToolResult,
    ToolSpec,
    specs_for_intent,
)

Existing = Callable[[dict[str, Any], CallContext], Optional[dict[str, Any]]]  # noqa: UP045
Validate = Callable[[dict[str, Any], CallContext], Optional[ToolResult]]  # noqa: UP045
Summary = Callable[[dict[str, Any], CallContext], str]
Execute = Callable[[dict[str, Any], CallContext], dict[str, Any]]


def booking_view(row: sqlite3.Row, status: str | None = None) -> dict[str, Any]:
    """A booking as the tools return it (never the customer id)."""
    view = {
        key: row[key]
        for key in (
            "booking_id",
            "pet_id",
            "pet_name",
            "service_type",
            "slot_id",
            "date",
            "start",
            "groomer",
        )
    }
    view["status"] = status or ("cancelled" if row["status"] == "cancelled" else "upcoming")
    return view


class SqliteToolRegistry:
    def __init__(
        self,
        db_path: str | Path,
        clock: Clock,
        *,
        secret: str | None = None,
        expiry_minutes: int = 10,
        seed: bool = True,
    ) -> None:
        self.db_path = str(db_path)
        self.conn = open_database(db_path, seed=seed)
        self._clock = clock
        key = (
            secret
            if secret is not None
            else os.environ.get("SERVICEMATE_CONFIRM_SECRET", "dev-only-secret")
        )
        self.gate = ConfirmationGate(key.encode("utf-8"), clock, expiry_minutes)

    def close(self) -> None:
        self.conn.close()

    # -- contract ------------------------------------------------------------
    def specs(self, intent: str | None = None) -> list[ToolSpec]:
        return specs_for_intent(intent)

    def call(self, name: str, args: dict[str, Any], ctx: CallContext) -> ToolResult:
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            return ToolResult.error(ErrorCode.UNKNOWN_TOOL, f"unknown tool {name}")
        if not isinstance(args, dict):
            return ToolResult.error(ErrorCode.INVALID_ARGS, "arguments must be an object")
        if args.get("customer_id") not in (None, ctx.customer_id):
            return ToolResult.error(ErrorCode.NOT_OWNED, "customer_id does not match the session")
        clean = {k: v for k, v in args.items() if k != "customer_id"}
        try:
            return handler(clean, ctx)
        except sqlite3.IntegrityError as exc:  # the constraints caught what the checks missed
            text = str(exc)
            if "bookings.pet_id" in text:
                return ToolResult.error(
                    ErrorCode.ONE_BOOKING_PER_PET_DAY, "that pet already has a booking that day"
                )
            if "bookings.slot_id" in text or "slots.booking_id" in text:
                return ToolResult.error(ErrorCode.SLOT_TAKEN, "that slot is no longer free")
            return ToolResult.error(ErrorCode.INTERNAL, "the database refused the change")
        except sqlite3.OperationalError as exc:
            locked = "locked" in str(exc).lower() or "busy" in str(exc).lower()
            if locked:
                return ToolResult.error(ErrorCode.DB_LOCKED, "the database is busy, try again")
            return ToolResult.error(ErrorCode.INTERNAL, "database error")

    # -- test and operations helpers -------------------------------------------
    def take_slot(self, slot_id: str) -> None:
        """Another customer takes a slot (a race between a check and a booking)."""
        with repo.transaction(self.conn):
            repo.take_slot(self.conn, slot_id)

    # -- read tools ------------------------------------------------------------
    def _tool_lookup_services(self, args: dict[str, Any], ctx: CallContext) -> ToolResult:
        species, size = args.get("species"), args.get("size")
        if species not in (None, "dog", "cat"):
            return ToolResult.error(ErrorCode.INVALID_ARGS, "species must be dog or cat")
        if size not in (None, *PET_SIZES):
            return ToolResult.error(ErrorCode.INVALID_ARGS, "size must be small, medium or large")
        services = [
            {
                "service_type": row["service_type"],
                "name": row["name"],
                "pet_size": row["pet_size"],
                "price": row["price"],
                "currency": row["currency"] or CURRENCY,
                "duration_minutes": row["duration_minutes"],
            }
            for row in repo.services(self.conn, size)
        ]
        return ToolResult.ok({"services": services, "opening_hours": OPENING_HOURS})

    def _tool_list_pets(self, args: dict[str, Any], ctx: CallContext) -> ToolResult:
        pets = [
            {
                "pet_id": row["pet_id"],
                "name": row["name"],
                "species": row["species"],
                "breed": row["breed"],
                "size": row["size"],
                "vaccinated": bool(row["vaccinated"]),
            }
            for row in repo.pets_of(self.conn, ctx.customer_id)
        ]
        return ToolResult.ok({"pets": pets})

    def _tool_check_slots(self, args: dict[str, Any], ctx: CallContext) -> ToolResult:
        missing = [k for k in ("date", "service_type") if not args.get(k)]
        if missing:
            return ToolResult.error(ErrorCode.INVALID_ARGS, f"missing: {', '.join(missing)}")
        try:
            day = date.fromisoformat(str(args["date"]))
        except ValueError:
            return ToolResult.error(ErrorCode.INVALID_ARGS, "date must be YYYY-MM-DD")
        if not repo.service_exists(self.conn, str(args["service_type"])):
            return ToolResult.error(ErrorCode.INVALID_ARGS, "unknown service_type")
        window = args.get("time_window")
        if window not in (None, *TIME_WINDOWS):
            return ToolResult.error(
                ErrorCode.INVALID_ARGS, "time_window must be morning or afternoon"
            )
        size = args.get("pet_size")
        if args.get("pet_id"):
            pet_row, error = self._own_pet(args["pet_id"], ctx)
            if error:
                return error
            size = pet_row["size"]
        if size not in PET_SIZES:
            return ToolResult.error(ErrorCode.INVALID_ARGS, "pet_id or pet_size is required")
        if day < ctx.session_date:
            return ToolResult.error(ErrorCode.PAST_DATE, "that date has already passed")
        if day.weekday() == CLOSED_WEEKDAY:
            return ToolResult.error(ErrorCode.CLOSED_DAY, "the centre is closed on Sunday")
        minutes = repo.service(self.conn, str(args["service_type"]), size)["duration_minutes"]
        groomer = str(args.get("groomer") or "").lower()
        found: list[dict[str, Any]] = []
        for row in repo.day_slots(self.conn, day.isoformat()):
            if groomer and row["groomer"].lower() != groomer:
                continue
            if window == "morning" and row["start"] >= "12:00":
                continue
            if window == "afternoon" and row["start"] < "12:00":
                continue
            end = end_time(row["start"], minutes)
            if end > f"{CLOSING_HOUR:02d}:00":
                continue
            found.append(
                {
                    "slot_id": row["slot_id"],
                    "date": row["date"],
                    "start": row["start"],
                    "end": end,
                    "groomer": row["groomer"],
                }
            )
        return ToolResult.ok({"date": day.isoformat(), "slots": found[:5]})

    def _tool_list_bookings(self, args: dict[str, Any], ctx: CallContext) -> ToolResult:
        status = args.get("status") or "upcoming"
        if status not in BOOKING_STATUSES:
            return ToolResult.error(ErrorCode.INVALID_ARGS, "unknown status")
        start = args.get("from_date")
        today = ctx.session_date.isoformat()
        rows = []
        for row in repo.bookings_of(self.conn, ctx.customer_id):
            shown = row["status"]
            if shown == "booked":
                shown = "upcoming" if row["date"] >= today else "past"
            if status != "all" and shown != status:
                continue
            if start and row["date"] < str(start):
                continue
            rows.append(booking_view(row, shown))
        return ToolResult.ok({"bookings": rows})

    # -- write tools -----------------------------------------------------------
    def _tool_book_grooming(self, args: dict[str, Any], ctx: CallContext) -> ToolResult:
        return self._two_phase(
            "book_grooming",
            args,
            ctx,
            self._existing_book,
            self._validate_book,
            self._summary_book,
            self._execute_book,
        )

    def _tool_cancel_booking(self, args: dict[str, Any], ctx: CallContext) -> ToolResult:
        return self._two_phase(
            "cancel_booking",
            args,
            ctx,
            self._existing_cancel,
            self._validate_cancel,
            self._summary_cancel,
            self._execute_cancel,
        )

    def _tool_reschedule_booking(self, args: dict[str, Any], ctx: CallContext) -> ToolResult:
        return self._two_phase(
            "reschedule_booking",
            args,
            ctx,
            self._existing_reschedule,
            self._validate_reschedule,
            self._summary_reschedule,
            self._execute_reschedule,
        )

    def _two_phase(
        self,
        tool: str,
        args: dict[str, Any],
        ctx: CallContext,
        existing: Existing,
        validate: Validate,
        summary: Summary,
        execute: Execute,
    ) -> ToolResult:
        args = dict(args)
        token = args.pop("confirm_token", None)
        if token is None:  # phase 1: propose, change nothing
            stored = existing(args, ctx)
            if stored is not None:
                return ToolResult.already_done(stored, "this change was already made")
            error = validate(args, ctx)
            if error is not None:
                return error
            with repo.transaction(self.conn):
                pending = self.gate.issue(
                    self.conn, ctx.customer_id, tool, args, summary(args, ctx)
                )
            return ToolResult.pending(**pending)

        key = idempotency.idempotency_key(ctx.customer_id, tool, args, str(token))
        with repo.transaction(self.conn):  # phase 2: check, execute and record as one step
            stored = idempotency.find(self.conn, key)
            if stored is not None:
                return ToolResult.already_done(stored, "this change was already made")
            row = self.gate.lookup(self.conn, str(token))
            problem = self.gate.check(self.conn, row, ctx.customer_id, tool, args)
            if problem is not None:
                text = (
                    "the confirmation has expired"
                    if problem is ErrorCode.CONFIRM_EXPIRED
                    else "no matching pending action"
                )
                return ToolResult.error(problem, text)
            assert row is not None
            error = validate(args, ctx)
            if error is not None:
                self.gate.mark(self.conn, row["id"], "failed")
                return error
            data = execute(args, ctx)
            idempotency.record(self.conn, key, ctx.customer_id, tool, data, self._clock.now())
            self.gate.mark(self.conn, row["id"], "done")
            return ToolResult.ok(data)

    # -- shared checks ---------------------------------------------------------
    def _own_pet(
        self, pet_id: Any, ctx: CallContext
    ) -> tuple[sqlite3.Row | None, ToolResult | None]:
        row = repo.pet(self.conn, str(pet_id))
        if row is None:
            return None, ToolResult.error(ErrorCode.PET_NOT_FOUND, f"no pet {pet_id}")
        if row["customer_id"] != ctx.customer_id:
            return None, ToolResult.error(ErrorCode.NOT_OWNED, f"{pet_id} is not your pet")
        return row, None

    def _own_booking(
        self, booking_id: Any, ctx: CallContext
    ) -> tuple[sqlite3.Row | None, ToolResult | None]:
        row = repo.booking(self.conn, str(booking_id))
        if row is None:
            return None, ToolResult.error(ErrorCode.BOOKING_NOT_FOUND, f"no booking {booking_id}")
        if row["customer_id"] != ctx.customer_id:
            return None, ToolResult.error(ErrorCode.NOT_OWNED, f"{booking_id} is not your booking")
        return row, None

    def _slot_problem(
        self, slot_id: Any, size: str, service_type: str, ctx: CallContext
    ) -> sqlite3.Row | ToolResult:
        row = repo.slot(self.conn, str(slot_id))
        if row is None:
            return ToolResult.error(ErrorCode.INVALID_ARGS, f"unknown slot {slot_id}")
        if row["date"] < ctx.session_date.isoformat():
            return ToolResult.error(ErrorCode.PAST_DATE, "that date has already passed")
        minutes = repo.service(self.conn, service_type, size)["duration_minutes"]
        if end_time(row["start"], minutes) > f"{CLOSING_HOUR:02d}:00":
            return ToolResult.error(
                ErrorCode.DURATION_MISMATCH, "the service would end after closing"
            )
        return row

    def _upcoming_problem(self, row: sqlite3.Row, ctx: CallContext) -> ToolResult | None:
        if row["status"] != "booked" or row["date"] < ctx.session_date.isoformat():
            return ToolResult.error(ErrorCode.NOT_UPCOMING, "only upcoming bookings can be changed")
        return None

    def _service_name(self, service_type: str) -> str:
        return str(repo.service(self.conn, service_type, "medium")["name"])

    # -- book --------------------------------------------------------------------
    def _existing_book(self, args: dict[str, Any], ctx: CallContext) -> dict[str, Any] | None:
        row = repo.existing_booking(
            self.conn,
            ctx.customer_id,
            str(args.get("pet_id")),
            str(args.get("slot_id")),
            str(args.get("service_type")),
        )
        return {"booking": booking_view(row)} if row else None

    def _validate_book(self, args: dict[str, Any], ctx: CallContext) -> ToolResult | None:
        missing = [k for k in ("pet_id", "service_type", "slot_id") if not args.get(k)]
        if missing:
            return ToolResult.error(ErrorCode.INVALID_ARGS, f"missing: {', '.join(missing)}")
        if not repo.service_exists(self.conn, str(args["service_type"])):
            return ToolResult.error(ErrorCode.INVALID_ARGS, "unknown service_type")
        pet_row, error = self._own_pet(args["pet_id"], ctx)
        if error:
            return error
        assert pet_row is not None
        if not pet_row["vaccinated"]:
            return ToolResult.error(
                ErrorCode.VACCINATION_REQUIRED, f"{pet_row['name']} has no valid vaccination record"
            )
        slot_row = self._slot_problem(args["slot_id"], pet_row["size"], args["service_type"], ctx)
        if isinstance(slot_row, ToolResult):
            return slot_row
        if slot_row["booking_id"] is not None:
            return ToolResult.error(ErrorCode.SLOT_TAKEN, "that slot is no longer free")
        if repo.pet_booked_on(self.conn, pet_row["pet_id"], slot_row["date"]):
            return ToolResult.error(
                ErrorCode.ONE_BOOKING_PER_PET_DAY,
                f"{pet_row['name']} already has a booking that day",
            )
        return None

    def _summary_book(self, args: dict[str, Any], ctx: CallContext) -> str:
        pet_row = repo.pet(self.conn, str(args["pet_id"]))
        slot_row = repo.slot(self.conn, str(args["slot_id"]))
        assert pet_row is not None and slot_row is not None
        service_row = repo.service(self.conn, args["service_type"], pet_row["size"])
        assert service_row is not None
        return (
            f"Book {pet_row['name']}'s {service_row['name']} on {pretty_day(slot_row['date'])} at "
            f"{slot_row['start']} with {slot_row['groomer']} (INR {service_row['price']})"
        )

    def _execute_book(self, args: dict[str, Any], ctx: CallContext) -> dict[str, Any]:
        pet_row = repo.pet(self.conn, str(args["pet_id"]))
        slot_row = repo.slot(self.conn, str(args["slot_id"]))
        assert pet_row is not None and slot_row is not None
        booking_id = repo.next_id(self.conn, "booking", "B")
        repo.insert_booking(
            self.conn,
            booking_id,
            ctx.customer_id,
            pet_row,
            args["service_type"],
            slot_row,
            self._clock.now(),
        )
        created = repo.booking(self.conn, booking_id)
        assert created is not None
        return {"booking": booking_view(created)}

    # -- cancel ------------------------------------------------------------------
    def _existing_cancel(self, args: dict[str, Any], ctx: CallContext) -> dict[str, Any] | None:
        row = repo.booking(self.conn, str(args.get("booking_id", "")))
        if row and row["customer_id"] == ctx.customer_id and row["status"] == "cancelled":
            return {"booking": booking_view(row)}
        return None

    def _validate_cancel(self, args: dict[str, Any], ctx: CallContext) -> ToolResult | None:
        if not args.get("booking_id"):
            return ToolResult.error(ErrorCode.INVALID_ARGS, "missing: booking_id")
        row, error = self._own_booking(args["booking_id"], ctx)
        if error:
            return error
        assert row is not None
        return self._upcoming_problem(row, ctx)

    def _summary_cancel(self, args: dict[str, Any], ctx: CallContext) -> str:
        row = repo.booking(self.conn, str(args["booking_id"]))
        assert row is not None
        return (
            f"Cancel {row['pet_name']}'s {self._service_name(row['service_type'])} on "
            f"{pretty_day(row['date'])} at {row['start']} (booking {row['booking_id']})"
        )

    def _execute_cancel(self, args: dict[str, Any], ctx: CallContext) -> dict[str, Any]:
        row = repo.booking(self.conn, str(args["booking_id"]))
        assert row is not None
        repo.cancel_booking(self.conn, row, self._clock.now())
        done = repo.booking(self.conn, row["booking_id"])
        assert done is not None
        return {"booking": booking_view(done, "cancelled")}

    # -- reschedule ----------------------------------------------------------------
    def _existing_reschedule(self, args: dict[str, Any], ctx: CallContext) -> dict[str, Any] | None:
        row = repo.booking(self.conn, str(args.get("booking_id", "")))
        if (
            row
            and row["customer_id"] == ctx.customer_id
            and row["status"] == "booked"
            and row["slot_id"] == args.get("new_slot_id")
        ):
            return {"booking": booking_view(row)}
        return None

    def _validate_reschedule(self, args: dict[str, Any], ctx: CallContext) -> ToolResult | None:
        missing = [k for k in ("booking_id", "new_slot_id") if not args.get(k)]
        if missing:
            return ToolResult.error(ErrorCode.INVALID_ARGS, f"missing: {', '.join(missing)}")
        row, error = self._own_booking(args["booking_id"], ctx)
        if error:
            return error
        assert row is not None
        problem = self._upcoming_problem(row, ctx)
        if problem:
            return problem
        pet_row = repo.pet(self.conn, row["pet_id"])
        assert pet_row is not None
        slot_row = self._slot_problem(
            args["new_slot_id"], pet_row["size"], row["service_type"], ctx
        )
        if isinstance(slot_row, ToolResult):
            return slot_row
        if slot_row["booking_id"] is not None:
            return ToolResult.error(ErrorCode.SLOT_TAKEN, "that slot is no longer free")
        if repo.pet_booked_on(self.conn, pet_row["pet_id"], slot_row["date"], row["booking_id"]):
            return ToolResult.error(
                ErrorCode.ONE_BOOKING_PER_PET_DAY,
                f"{pet_row['name']} already has a booking that day",
            )
        return None

    def _summary_reschedule(self, args: dict[str, Any], ctx: CallContext) -> str:
        row = repo.booking(self.conn, str(args["booking_id"]))
        slot_row = repo.slot(self.conn, str(args["new_slot_id"]))
        assert row is not None and slot_row is not None
        return (
            f"Move {row['pet_name']}'s {self._service_name(row['service_type'])} (booking "
            f"{row['booking_id']}) from {pretty_day(row['date'])} {row['start']} to "
            f"{pretty_day(slot_row['date'])} {slot_row['start']} with {slot_row['groomer']}"
        )

    def _execute_reschedule(self, args: dict[str, Any], ctx: CallContext) -> dict[str, Any]:
        row = repo.booking(self.conn, str(args["booking_id"]))
        new_slot = repo.slot(self.conn, str(args["new_slot_id"]))
        assert row is not None and new_slot is not None
        repo.move_booking(self.conn, row, new_slot, self._clock.now())
        moved = repo.booking(self.conn, row["booking_id"])
        assert moved is not None
        return {"booking": booking_view(moved, "upcoming")}
