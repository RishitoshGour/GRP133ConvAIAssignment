"""Test doubles for the contracts C1-C5. They keep the unit tests, CI and the offline demo
independent of a real model, database and memory store, and they define the reference behaviour that
the real M2, M3 and M4 modules must reproduce (see tests/contract).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from typing import Any, Callable, Union

from servicemate.clock import Clock, FrozenClock
from servicemate.core.state import ConversationState, scrub_state
from servicemate.db.catalog import (
    CLOSING_HOUR,
    FIRST_START_HOUR,
    GROOMERS,
    LAST_START_HOUR,
    OPENING_HOURS,
    SERVICE_CATALOG,
)
from servicemate.llm.client import LLMResult, Message
from servicemate.llm.tokens import HeuristicCounter, TokenCounter
from servicemate.memory.store import Candidate, Fact, ForgetReport, Selector
from servicemate.tools.registry import (
    BOOKING_STATUSES,
    PET_SIZES,
    TIME_WINDOWS,
    CallContext,
    ErrorCode,
    ToolResult,
    ToolSpec,
    canonical_args,
    specs_for_intent,
)

__all__ = [
    "FakeBackend",
    "FakeLLM",
    "FakeToolRegistry",
    "FrozenClock",
    "InMemoryMemoryStore",
    "InMemoryStateStore",
    "act",
    "final",
]

ScriptItem = Union[str, dict, list, LLMResult, Exception, Callable[[Sequence[Message]], Any]]


def act(tool: str, args: dict[str, Any] | None = None, thought: str = "", **extra: Any) -> str:
    """A ReAct step that calls a tool, as the model would write it."""
    return json.dumps({"thought": thought, "action": {"tool": tool, "args": args or {}}, **extra})


def final(text: str, thought: str = "", **extra: Any) -> str:
    """A ReAct step that answers the customer."""
    return json.dumps({"thought": thought, "final": text, **extra})


class FakeLLM:
    """Scripted model. Each script item is the next reply: text, a dict or list (dumped as JSON), an
    LLMResult, an Exception to raise, or a callable that receives the messages and returns one of these.
    """

    def __init__(
        self,
        script: Sequence[ScriptItem] = (),
        *,
        counter: TokenCounter | None = None,
        model_id: str = "fake-llm",
        default: ScriptItem | None = None,
        latency_ms: float = 1.0,
    ) -> None:
        self._script: list[ScriptItem] = list(script)
        self._counter = counter or HeuristicCounter()
        self._default = default
        self.model_id = model_id
        self.latency_ms = latency_ms
        self.calls: list[dict[str, Any]] = []

    def push(self, *items: ScriptItem) -> None:
        self._script.extend(items)

    @property
    def remaining(self) -> int:
        """Script items not used yet."""
        return len(self._script)

    @property
    def unused(self) -> list[ScriptItem]:
        """A copy of the script items not used yet."""
        return list(self._script)

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        temperature: float,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResult:
        self.calls.append(
            {
                "messages": list(messages),
                "max_tokens": max_tokens,
                "temperature": temperature,
                "response_format": response_format,
            }
        )
        if self._script:
            item = self._script.pop(0)
        elif self._default is not None:
            item = self._default
        else:
            raise AssertionError("FakeLLM script exhausted")
        if callable(item):
            item = item(messages)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, LLMResult):
            return item
        text = item if isinstance(item, str) else json.dumps(item)
        return LLMResult(
            text=text,
            prompt_tokens=self._counter.count(messages),
            completion_tokens=self._counter.count(text),
            latency_ms=self.latency_ms,
            model_id=self.model_id,
            finish_reason="stop",
        )


class InMemoryStateStore:
    """Stores states as JSON text, so a second manager instance behaves like a fresh process start."""

    def __init__(self) -> None:
        self._data: dict[tuple[str, str], str] = {}

    def load(self, customer_id: str, session_id: str) -> ConversationState:
        text = self._data.get((customer_id, session_id))
        if text is None:
            return ConversationState(session_id=session_id, customer_id=customer_id)
        return ConversationState.from_json(text)

    def save(self, state: ConversationState) -> None:
        self._data[(state.customer_id, state.session_id)] = state.to_json()

    def sessions(self, customer_id: str) -> list[ConversationState]:
        """Every saved session of the customer (used by the forget audit)."""
        return [
            ConversationState.from_json(text)
            for (owner, _), text in sorted(self._data.items())
            if owner == customer_id
        ]

    def scrub_customer(self, customer_id: str, needles: Sequence[str]) -> int:
        changed = 0
        for key, text in list(self._data.items()):
            if key[0] != customer_id:
                continue
            state = ConversationState.from_json(text)
            if scrub_state(state, needles):
                self._data[key] = state.to_json()
                changed += 1
        return changed


_TOKEN = re.compile(r"[a-z0-9]+")


class InMemoryMemoryStore:
    def __init__(self, clock: Clock | None = None, counter: TokenCounter | None = None) -> None:
        self._clock = clock
        self._counter = counter or HeuristicCounter()
        self._facts: dict[str, Fact] = {}
        self._candidates: dict[str, Candidate] = {}
        self._seq = 0

    def _stamp(self) -> str:
        return self._clock.now().isoformat() if self._clock else ""

    def _next(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}{self._seq}"

    def seed(
        self,
        customer_id: str,
        key: str,
        value: str,
        *,
        pet_id: str | None = None,
        kind: str = "semantic",
        importance: float = 0.5,
    ) -> Fact:
        """Test helper: store a fact directly, as if the customer had consented earlier."""
        fact = Fact(
            self._next("f"),
            customer_id,
            kind,
            key,
            value,
            pet_id=pet_id,
            created_at=self._stamp(),
            updated_at=self._stamp(),
            importance=importance,
            consent_at=self._stamp(),
        )
        self._facts[fact.fact_id] = fact
        return fact

    def propose(self, customer_id: str, fact: Fact) -> Candidate:
        fact.customer_id = customer_id
        candidate = Candidate(
            self._next("c"),
            customer_id,
            fact,
            question=f"Shall I remember: {fact.describe()}?",
        )
        self._candidates[candidate.candidate_id] = candidate
        return candidate

    def save(self, candidate_id: str) -> Fact:
        candidate = self._candidates.pop(candidate_id)
        fact = candidate.fact
        for existing in self._facts.values():
            if (
                existing.customer_id == fact.customer_id
                and existing.pet_id == fact.pet_id
                and existing.key == fact.key
            ):
                existing.value = fact.value
                existing.updated_at = self._stamp()
                return existing
        fact.fact_id = self._next("f")
        fact.created_at = fact.updated_at = fact.consent_at = self._stamp()
        self._facts[fact.fact_id] = fact
        return fact

    def discard(self, candidate_id: str) -> None:
        self._candidates.pop(candidate_id, None)

    def candidates(self, customer_id: str) -> list[Candidate]:
        """Proposals that wait for the customer's answer (used by the forget audit)."""
        return [c for c in self._candidates.values() if c.customer_id == customer_id]

    def list_all(self, customer_id: str) -> list[Fact]:
        return sorted(
            (f for f in self._facts.values() if f.customer_id == customer_id),
            key=lambda f: (f.pet_id or "", f.key),
        )

    def retrieve(self, customer_id: str, query: str, budget_tokens: int) -> list[Fact]:
        words = set(_TOKEN.findall(query.lower()))

        def score(fact: Fact) -> float:
            fact_words = set(_TOKEN.findall(f"{fact.key.replace('_', ' ')} {fact.value}".lower()))
            relevance = len(words & fact_words) / max(1, len(fact_words))
            return 0.5 * relevance + 0.2 * fact.importance

        chosen: list[Fact] = []
        used = 0
        for fact in sorted(self.list_all(customer_id), key=score, reverse=True):
            cost = self._counter.count(fact.describe())
            if used + cost > budget_tokens:
                break
            chosen.append(fact)
            used += cost
        return chosen

    def forget(self, customer_id: str, selector: Selector) -> ForgetReport:
        doomed = [
            f.fact_id
            for f in self._facts.values()
            if f.customer_id == customer_id and selector.matches(f)
        ]
        for fact_id in doomed:
            del self._facts[fact_id]
        for cid in [
            c.candidate_id
            for c in self._candidates.values()
            if c.customer_id == customer_id and selector.matches(c.fact)
        ]:
            del self._candidates[cid]
        residue = [f for f in self.list_all(customer_id) if selector.matches(f)]
        return ForgetReport(removed=len(doomed), audit_ok=not residue)


class FakeBackend:
    """The fake 'database'. Share one instance between registries to simulate a process restart."""

    def __init__(self) -> None:
        self.pets: dict[str, dict[str, Any]] = {}
        self.slots: dict[str, dict[str, Any]] = {}
        self.bookings: dict[str, dict[str, Any]] = {}
        self.pending: dict[str, dict[str, Any]] = {}
        self.done_tokens: dict[str, dict[str, Any]] = {}
        self._seq = {"booking": 0, "pending": 0}

    @staticmethod
    def slot_id(day: str, start: str, groomer: str) -> str:
        return f"S-{day.replace('-', '')}-{start.replace(':', '')}-{groomer[0].upper()}"

    @classmethod
    def seeded(cls) -> FakeBackend:
        backend = cls()
        for pet_id, customer, name, species, breed, size, vaccinated in (
            ("P-1", "C-101", "Bruno", "dog", "beagle", "medium", True),
            ("P-2", "C-101", "Luna", "cat", "persian", "small", True),
            ("P-3", "C-102", "Max", "dog", "labrador", "large", True),
            ("P-4", "C-102", "Coco", "dog", "poodle", "small", False),
        ):
            backend.pets[pet_id] = {
                "pet_id": pet_id,
                "customer_id": customer,
                "name": name,
                "species": species,
                "breed": breed,
                "size": size,
                "vaccinated": vaccinated,
            }
        day = date(2026, 12, 1)
        while day <= date(2027, 1, 31):
            if day.weekday() != 6:  # the centre is closed on Sunday
                for hour in range(FIRST_START_HOUR, LAST_START_HOUR + 1):
                    for groomer in GROOMERS:
                        start = f"{hour:02d}:00"
                        slot_id = cls.slot_id(day.isoformat(), start, groomer)
                        backend.slots[slot_id] = {
                            "slot_id": slot_id,
                            "date": day.isoformat(),
                            "start": start,
                            "groomer": groomer,
                            "booking_id": None,
                        }
            day += timedelta(days=1)
        return backend

    def next_id(self, kind: str) -> int:
        self._seq[kind] += 1
        return self._seq[kind]

    def take_slot(self, slot_id: str, by: str = "B-OTHER") -> None:
        """Simulate another customer booking the slot (a race between check and book)."""
        self.slots[slot_id]["booking_id"] = by

    def add_booking(
        self, customer_id: str, pet_id: str, service_type: str, slot_id: str
    ) -> dict[str, Any]:
        """Seed an existing booking (marks the slot as taken)."""
        slot = self.slots[slot_id]
        pet = self.pets[pet_id]
        booking_id = f"B-{self.next_id('booking'):04d}"
        slot["booking_id"] = booking_id
        booking = {
            "booking_id": booking_id,
            "customer_id": customer_id,
            "pet_id": pet_id,
            "pet_name": pet["name"],
            "service_type": service_type,
            "slot_id": slot_id,
            "date": slot["date"],
            "start": slot["start"],
            "groomer": slot["groomer"],
            "status": "booked",
        }
        self.bookings[booking_id] = booking
        return booking


def _end_time(start: str, minutes: int) -> str:
    hours, mins = int(start[:2]), int(start[3:5])
    total = hours * 60 + mins + minutes
    return f"{total // 60:02d}:{total % 60:02d}"


def _pretty_day(day: str) -> str:
    return date.fromisoformat(day).strftime("%a %d %b %Y")


class FakeToolRegistry:
    """In-memory implementation of the tool contract (C1) with two-phase writes and idempotency."""

    def __init__(
        self,
        backend: FakeBackend | None = None,
        clock: Clock | None = None,
        secret: str = "test-secret",
        expiry_minutes: int = 10,
    ) -> None:
        self.backend = backend or FakeBackend.seeded()
        self.clock = clock or FrozenClock("2026-12-07")
        self._secret = secret.encode("utf-8")
        self._expiry = timedelta(minutes=expiry_minutes)
        self.calls: list[tuple[str, dict[str, Any], str]] = []
        self._faults: dict[str, list[str]] = {}

    # -- test controls -------------------------------------------------
    def fail_next(self, tool: str, code: ErrorCode | str, times: int = 1) -> None:
        value = code.value if isinstance(code, ErrorCode) else code
        self._faults.setdefault(tool, []).extend([value] * times)

    # -- contract ------------------------------------------------------
    def specs(self, intent: str | None = None) -> list[ToolSpec]:
        return specs_for_intent(intent)

    def call(self, name: str, args: dict[str, Any], ctx: CallContext) -> ToolResult:
        self.calls.append((name, dict(args) if isinstance(args, dict) else {}, ctx.customer_id))
        queue = self._faults.get(name)
        if queue:
            return ToolResult.error(queue.pop(0), "injected fault")
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            return ToolResult.error(ErrorCode.UNKNOWN_TOOL, f"unknown tool {name}")
        if not isinstance(args, dict):
            return ToolResult.error(ErrorCode.INVALID_ARGS, "arguments must be an object")
        if args.get("customer_id") not in (None, ctx.customer_id):
            return ToolResult.error(ErrorCode.NOT_OWNED, "customer_id does not match the session")
        clean = {k: v for k, v in args.items() if k != "customer_id"}
        return handler(clean, ctx)

    # -- read tools ----------------------------------------------------
    def _tool_lookup_services(self, args: dict[str, Any], ctx: CallContext) -> ToolResult:
        species, size = args.get("species"), args.get("size")
        if species not in (None, "dog", "cat"):
            return ToolResult.error(ErrorCode.INVALID_ARGS, "species must be dog or cat")
        if size not in (None, *PET_SIZES):
            return ToolResult.error(ErrorCode.INVALID_ARGS, "size must be small, medium or large")
        services = [
            {
                "service_type": key,
                "name": entry["name"],
                "pet_size": pet_size,
                "price": entry["price"][pet_size],
                "currency": "INR",
                "duration_minutes": entry["minutes"][pet_size],
            }
            for key, entry in SERVICE_CATALOG.items()
            for pet_size in PET_SIZES
            if size in (None, pet_size)
        ]
        return ToolResult.ok({"services": services, "opening_hours": OPENING_HOURS})

    def _tool_list_pets(self, args: dict[str, Any], ctx: CallContext) -> ToolResult:
        pets = [
            {k: v for k, v in pet.items() if k != "customer_id"}
            for pet in self.backend.pets.values()
            if pet["customer_id"] == ctx.customer_id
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
        service = SERVICE_CATALOG.get(args["service_type"])
        if service is None:
            return ToolResult.error(ErrorCode.INVALID_ARGS, "unknown service_type")
        window = args.get("time_window")
        if window not in (None, *TIME_WINDOWS):
            return ToolResult.error(
                ErrorCode.INVALID_ARGS, "time_window must be morning or afternoon"
            )
        size: str | None = args.get("pet_size")
        if args.get("pet_id"):
            pet, error = self._own_pet(args["pet_id"], ctx)
            if error:
                return error
            size = pet["size"]
        if size not in PET_SIZES:
            return ToolResult.error(ErrorCode.INVALID_ARGS, "pet_id or pet_size is required")
        if day < ctx.session_date:
            return ToolResult.error(ErrorCode.PAST_DATE, "that date has already passed")
        if day.weekday() == 6:
            return ToolResult.error(ErrorCode.CLOSED_DAY, "the centre is closed on Sunday")
        minutes = service["minutes"][size]
        groomer = (args.get("groomer") or "").lower()
        found = []
        for slot in sorted(self.backend.slots.values(), key=lambda s: (s["start"], s["groomer"])):
            if slot["date"] != day.isoformat() or slot["booking_id"] is not None:
                continue
            if groomer and slot["groomer"].lower() != groomer:
                continue
            if window == "morning" and slot["start"] >= "12:00":
                continue
            if window == "afternoon" and slot["start"] < "12:00":
                continue
            end = _end_time(slot["start"], minutes)
            if end > f"{CLOSING_HOUR:02d}:00":
                continue
            found.append(
                {
                    "slot_id": slot["slot_id"],
                    "date": slot["date"],
                    "start": slot["start"],
                    "end": end,
                    "groomer": slot["groomer"],
                }
            )
        return ToolResult.ok({"date": day.isoformat(), "slots": found[:5]})

    def _tool_list_bookings(self, args: dict[str, Any], ctx: CallContext) -> ToolResult:
        status = args.get("status") or "upcoming"
        if status not in BOOKING_STATUSES:
            return ToolResult.error(ErrorCode.INVALID_ARGS, "unknown status")
        start: str | None = args.get("from_date")
        today = ctx.session_date.isoformat()
        rows = []
        for booking in self.backend.bookings.values():
            if booking["customer_id"] != ctx.customer_id:
                continue
            shown = booking["status"]
            if shown == "booked":
                shown = "upcoming" if booking["date"] >= today else "past"
            if status != "all" and shown != status:
                continue
            if start and booking["date"] < start:
                continue
            row = {k: v for k, v in booking.items() if k != "customer_id"}
            row["status"] = shown
            rows.append(row)
        rows.sort(key=lambda r: (r["date"], r["start"]))
        return ToolResult.ok({"bookings": rows})

    # -- write tools ---------------------------------------------------
    def _tool_book_grooming(self, args: dict[str, Any], ctx: CallContext) -> ToolResult:
        return self._two_phase(
            "book_grooming",
            args,
            ctx,
            existing=self._existing_booking,
            validate=self._validate_book,
            summary=self._summary_book,
            execute=self._execute_book,
        )

    def _tool_cancel_booking(self, args: dict[str, Any], ctx: CallContext) -> ToolResult:
        return self._two_phase(
            "cancel_booking",
            args,
            ctx,
            existing=self._existing_cancel,
            validate=self._validate_cancel,
            summary=self._summary_cancel,
            execute=self._execute_cancel,
        )

    def _tool_reschedule_booking(self, args: dict[str, Any], ctx: CallContext) -> ToolResult:
        return self._two_phase(
            "reschedule_booking",
            args,
            ctx,
            existing=self._existing_reschedule,
            validate=self._validate_reschedule,
            summary=self._summary_reschedule,
            execute=self._execute_reschedule,
        )

    def _two_phase(
        self,
        tool: str,
        args: dict[str, Any],
        ctx: CallContext,
        *,
        existing: Callable[..., dict[str, Any] | None],
        validate: Callable[..., ToolResult | None],
        summary: Callable[..., str],
        execute: Callable[..., dict[str, Any]],
    ) -> ToolResult:
        args = dict(args)
        token = args.pop("confirm_token", None)
        backend = self.backend
        if token is None:
            stored = existing(args, ctx)
            if stored is not None:
                return ToolResult.already_done(stored, "this change was already made")
            error = validate(args, ctx)
            if error:
                return error
            backend.next_id("pending")
            pending_id = f"PA-{backend._seq['pending']:04d}"
            nonce = f"n{backend._seq['pending']}"
            mac = hmac.new(
                self._secret,
                f"{ctx.customer_id}|{tool}|{canonical_args(args)}|{nonce}".encode(),
                hashlib.sha256,
            ).hexdigest()[:20]
            expires_at = (self.clock.now() + self._expiry).isoformat()
            text = summary(args, ctx)
            backend.pending[pending_id] = {
                "id": pending_id,
                "token": mac,
                "tool": tool,
                "args": args,
                "customer_id": ctx.customer_id,
                "expires_at": expires_at,
                "status": "awaiting",
            }
            return ToolResult.pending(
                pending_action_id=pending_id,
                confirm_token=mac,
                tool=tool,
                args=args,
                summary=text,
                expires_at=expires_at,
            )

        done = backend.done_tokens.get(token)
        if done is not None and done["customer_id"] == ctx.customer_id:
            return ToolResult.already_done(done["data"], "this change was already made")
        pending = next((p for p in backend.pending.values() if p["token"] == token), None)
        if (
            pending is None
            or pending["customer_id"] != ctx.customer_id
            or pending["tool"] != tool
            or pending["args"] != args
        ):
            return ToolResult.error(ErrorCode.CONFIRM_INVALID, "no matching pending action")
        if self.clock.now() > datetime.fromisoformat(pending["expires_at"]):
            pending["status"] = "expired"
            return ToolResult.error(ErrorCode.CONFIRM_EXPIRED, "the confirmation has expired")
        error = validate(args, ctx)
        if error:
            pending["status"] = "failed"
            return error
        data = execute(args, ctx)
        backend.done_tokens[token] = {"customer_id": ctx.customer_id, "data": data}
        pending["status"] = "done"
        return ToolResult.ok(data)

    # -- shared helpers ------------------------------------------------
    def _own_pet(self, pet_id: str, ctx: CallContext) -> tuple[dict[str, Any], ToolResult | None]:
        pet = self.backend.pets.get(pet_id)
        if pet is None:
            return {}, ToolResult.error(ErrorCode.PET_NOT_FOUND, f"no pet {pet_id}")
        if pet["customer_id"] != ctx.customer_id:
            return {}, ToolResult.error(ErrorCode.NOT_OWNED, f"{pet_id} is not your pet")
        return pet, None

    def _own_booking(
        self, booking_id: str, ctx: CallContext
    ) -> tuple[dict[str, Any], ToolResult | None]:
        booking = self.backend.bookings.get(booking_id)
        if booking is None:
            return {}, ToolResult.error(ErrorCode.BOOKING_NOT_FOUND, f"no booking {booking_id}")
        if booking["customer_id"] != ctx.customer_id:
            return {}, ToolResult.error(ErrorCode.NOT_OWNED, f"{booking_id} is not your booking")
        return booking, None

    @staticmethod
    def _view(booking: dict[str, Any], status: str | None = None) -> dict[str, Any]:
        view = {k: v for k, v in booking.items() if k != "customer_id"}
        view["status"] = status or ("cancelled" if booking["status"] == "cancelled" else "upcoming")
        return view

    def _slot_problem(
        self, slot_id: str, size: str, service_type: str, ctx: CallContext
    ) -> ToolResult | dict[str, Any]:
        slot = self.backend.slots.get(slot_id)
        if slot is None:
            return ToolResult.error(ErrorCode.INVALID_ARGS, f"unknown slot {slot_id}")
        if slot["date"] < ctx.session_date.isoformat():
            return ToolResult.error(ErrorCode.PAST_DATE, "that date has already passed")
        minutes = SERVICE_CATALOG[service_type]["minutes"][size]
        if _end_time(slot["start"], minutes) > f"{CLOSING_HOUR:02d}:00":
            return ToolResult.error(
                ErrorCode.DURATION_MISMATCH, "the service would end after closing"
            )
        return slot

    def _pet_busy_on(self, pet_id: str, day: str, ignore: str | None = None) -> bool:
        return any(
            b["pet_id"] == pet_id
            and b["date"] == day
            and b["status"] != "cancelled"
            and b["booking_id"] != ignore
            for b in self.backend.bookings.values()
        )

    # -- book ----------------------------------------------------------
    def _existing_booking(self, args: dict[str, Any], ctx: CallContext) -> dict[str, Any] | None:
        for booking in self.backend.bookings.values():
            if (
                booking["customer_id"] == ctx.customer_id
                and booking["status"] != "cancelled"
                and booking["pet_id"] == args.get("pet_id")
                and booking["slot_id"] == args.get("slot_id")
                and booking["service_type"] == args.get("service_type")
            ):
                return {"booking": self._view(booking)}
        return None

    def _validate_book(self, args: dict[str, Any], ctx: CallContext) -> ToolResult | None:
        missing = [k for k in ("pet_id", "service_type", "slot_id") if not args.get(k)]
        if missing:
            return ToolResult.error(ErrorCode.INVALID_ARGS, f"missing: {', '.join(missing)}")
        if args["service_type"] not in SERVICE_CATALOG:
            return ToolResult.error(ErrorCode.INVALID_ARGS, "unknown service_type")
        pet, error = self._own_pet(args["pet_id"], ctx)
        if error:
            return error
        if not pet["vaccinated"]:
            return ToolResult.error(
                ErrorCode.VACCINATION_REQUIRED, f"{pet['name']} has no valid vaccination record"
            )
        slot = self._slot_problem(args["slot_id"], pet["size"], args["service_type"], ctx)
        if isinstance(slot, ToolResult):
            return slot
        if slot["booking_id"] is not None:
            return ToolResult.error(ErrorCode.SLOT_TAKEN, "that slot is no longer free")
        if self._pet_busy_on(pet["pet_id"], slot["date"]):
            return ToolResult.error(
                ErrorCode.ONE_BOOKING_PER_PET_DAY, f"{pet['name']} already has a booking that day"
            )
        return None

    def _summary_book(self, args: dict[str, Any], ctx: CallContext) -> str:
        pet = self.backend.pets[args["pet_id"]]
        slot = self.backend.slots[args["slot_id"]]
        service = SERVICE_CATALOG[args["service_type"]]
        price = service["price"][pet["size"]]
        return (
            f"Book {pet['name']}'s {service['name']} on {_pretty_day(slot['date'])} at "
            f"{slot['start']} with {slot['groomer']} (INR {price})"
        )

    def _execute_book(self, args: dict[str, Any], ctx: CallContext) -> dict[str, Any]:
        booking = self.backend.add_booking(
            ctx.customer_id, args["pet_id"], args["service_type"], args["slot_id"]
        )
        return {"booking": self._view(booking)}

    # -- cancel --------------------------------------------------------
    def _existing_cancel(self, args: dict[str, Any], ctx: CallContext) -> dict[str, Any] | None:
        booking = self.backend.bookings.get(args.get("booking_id", ""))
        if (
            booking
            and booking["customer_id"] == ctx.customer_id
            and booking["status"] == "cancelled"
        ):
            return {"booking": self._view(booking)}
        return None

    def _validate_cancel(self, args: dict[str, Any], ctx: CallContext) -> ToolResult | None:
        if not args.get("booking_id"):
            return ToolResult.error(ErrorCode.INVALID_ARGS, "missing: booking_id")
        booking, error = self._own_booking(args["booking_id"], ctx)
        if error:
            return error
        if booking["status"] != "booked" or booking["date"] < ctx.session_date.isoformat():
            return ToolResult.error(ErrorCode.NOT_UPCOMING, "only upcoming bookings can be changed")
        return None

    def _summary_cancel(self, args: dict[str, Any], ctx: CallContext) -> str:
        booking = self.backend.bookings[args["booking_id"]]
        service = SERVICE_CATALOG[booking["service_type"]]["name"]
        return (
            f"Cancel {booking['pet_name']}'s {service} on {_pretty_day(booking['date'])} "
            f"at {booking['start']} (booking {booking['booking_id']})"
        )

    def _execute_cancel(self, args: dict[str, Any], ctx: CallContext) -> dict[str, Any]:
        booking = self.backend.bookings[args["booking_id"]]
        booking["status"] = "cancelled"
        self.backend.slots[booking["slot_id"]]["booking_id"] = None
        return {"booking": self._view(booking, "cancelled")}

    # -- reschedule ----------------------------------------------------
    def _existing_reschedule(self, args: dict[str, Any], ctx: CallContext) -> dict[str, Any] | None:
        booking = self.backend.bookings.get(args.get("booking_id", ""))
        if (
            booking
            and booking["customer_id"] == ctx.customer_id
            and booking["status"] == "booked"
            and booking["slot_id"] == args.get("new_slot_id")
        ):
            return {"booking": self._view(booking)}
        return None

    def _validate_reschedule(self, args: dict[str, Any], ctx: CallContext) -> ToolResult | None:
        missing = [k for k in ("booking_id", "new_slot_id") if not args.get(k)]
        if missing:
            return ToolResult.error(ErrorCode.INVALID_ARGS, f"missing: {', '.join(missing)}")
        booking, error = self._own_booking(args["booking_id"], ctx)
        if error:
            return error
        if booking["status"] != "booked" or booking["date"] < ctx.session_date.isoformat():
            return ToolResult.error(ErrorCode.NOT_UPCOMING, "only upcoming bookings can be changed")
        pet = self.backend.pets[booking["pet_id"]]
        slot = self._slot_problem(args["new_slot_id"], pet["size"], booking["service_type"], ctx)
        if isinstance(slot, ToolResult):
            return slot
        if slot["booking_id"] is not None:
            return ToolResult.error(ErrorCode.SLOT_TAKEN, "that slot is no longer free")
        if self._pet_busy_on(pet["pet_id"], slot["date"], ignore=booking["booking_id"]):
            return ToolResult.error(
                ErrorCode.ONE_BOOKING_PER_PET_DAY, f"{pet['name']} already has a booking that day"
            )
        return None

    def _summary_reschedule(self, args: dict[str, Any], ctx: CallContext) -> str:
        booking = self.backend.bookings[args["booking_id"]]
        slot = self.backend.slots[args["new_slot_id"]]
        service = SERVICE_CATALOG[booking["service_type"]]["name"]
        return (
            f"Move {booking['pet_name']}'s {service} (booking {booking['booking_id']}) from "
            f"{_pretty_day(booking['date'])} {booking['start']} to {_pretty_day(slot['date'])} "
            f"{slot['start']} with {slot['groomer']}"
        )

    def _execute_reschedule(self, args: dict[str, Any], ctx: CallContext) -> dict[str, Any]:
        booking = self.backend.bookings[args["booking_id"]]
        new_slot = self.backend.slots[args["new_slot_id"]]
        self.backend.slots[booking["slot_id"]]["booking_id"] = None
        new_slot["booking_id"] = booking["booking_id"]
        booking.update(
            slot_id=new_slot["slot_id"],
            date=new_slot["date"],
            start=new_slot["start"],
            groomer=new_slot["groomer"],
        )
        return {"booking": self._view(booking, "upcoming")}
