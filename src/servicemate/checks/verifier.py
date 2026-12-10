"""Claim verifier (the team's own improvement, Task 6): no reply may claim a change that no tool made.

The agent only proposes a change; the manager executes it after the customer's yes, reads it back and then
writes the confirmation itself from the tool result. A reply that the model drafted can still say "Your booking
is confirmed!" when nothing happened (a pending proposal, a failed tool, no tool call at all). The guard looks at
every model-drafted reply and finds claims of a completed change (booked, cancelled, rescheduled, or a bare
"done"). A claim is supported when

  * the tools of this turn made such a change (a successful write), or
  * for a statement about an existing booking ("your booking is confirmed"), the saved state shows that such a
    change was completed earlier in the session.

An unsupported claim replaces the whole reply with an honest one that says what is really the case (a proposal
waits for the customer's yes, a tool failed, nothing was changed). Replies that code wrote itself (workflows,
refusals, the confirmation after a verified write) are not checked: they are built from tool results.

`ClaimGuard(enforce=False)` only observes: it writes the same `claim_check` events and changes nothing. That is
the "without verifier" arm of the experiment and what the evaluation uses to count false success claims.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from servicemate.agent.messages import honest_failure
from servicemate.agent.types import ToolCallRecord
from servicemate.core.state import ConversationState
from servicemate.observability.logger import AuditLogger, BoundLogger
from servicemate.tools.registry import CallContext

SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
# a sentence with one of these is a question, an offer, a condition or a denial, not a claim
NOT_A_CLAIM = re.compile(
    r"\?|\b(?:shall|should|can|could|would|will|may|might|if|once|when|after|before|until|unless|"
    r"waiting|wait|please confirm|reply yes|to confirm|want me to|like me to|need to|going to|"
    r"not|never|cannot|unable|nothing)\b|n't\b|'ll\b|"
    r"\b(?:slot|time|day|date|it|that|they)\b[^.!?]{0,24}\b(?:already|fully)\s+(?:booked|taken|reserved)\b|"
    r"\bfully booked\b",
    re.IGNORECASE,
)
_PERFECT = r"i(?:(?:'ve|\s+have)\s+|\s+)(?:just\s+|now\s+|successfully\s+|already\s+)?"
_PASSIVE = r"(?:is|are|was|were|has been|have been|been)\s+(?:now\s+|successfully\s+|all\s+)?"
_NOUN = r"(?:booking|appointment|reservation|visit|grooming|groom|bath|trim|slot)"

# (kind, form, pattern); form "action" = something done in this message, "state" = how a booking stands
CLAIMS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "booked",
        "action",
        re.compile(
            r"\b" + _PERFECT + r"(?:booked|scheduled|reserved|made\s+(?:a|the|your|that)\s+"
            r"(?:booking|reservation|appointment))\b|\bsuccessfully\s+(?:booked|scheduled|reserved)\b|"
            r"\byou(?:'re|\s+are)\s+(?:all set|booked)\b|\bbooking\s+(?:is\s+)?(?:done|complete[d]?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "booked",
        "state",
        re.compile(
            r"\b"
            + _NOUN
            + r"\b[^.!?]{0,40}\b"
            + _PASSIVE
            + r"(?:booked|scheduled|reserved|confirmed)\b|"
            r"\b(?:booking|appointment|reservation)\s+confirmed\b",
            re.IGNORECASE,
        ),
    ),
    (
        "cancelled",
        "action",
        re.compile(
            r"\b" + _PERFECT + r"cancel(?:l)?ed\b|\bsuccessfully\s+cancel(?:l)?ed\b",
            re.IGNORECASE,
        ),
    ),
    (
        "cancelled",
        "state",
        re.compile(
            r"\b" + _NOUN + r"\b[^.!?]{0,40}\b" + _PASSIVE + r"cancel(?:l)?ed\b",
            re.IGNORECASE,
        ),
    ),
    (
        "rescheduled",
        "action",
        re.compile(
            r"\b"
            + _PERFECT
            + r"(?:rescheduled|moved|shifted)\b|\bsuccessfully\s+(?:rescheduled|moved)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "rescheduled",
        "state",
        re.compile(
            r"\b" + _NOUN + r"\b[^.!?]{0,40}\b" + _PASSIVE + r"(?:rescheduled|moved|shifted)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "change",
        "action",
        re.compile(r"^\W*(?:done|all set|booked|confirmed|cancelled|canceled)\W*$", re.IGNORECASE),
    ),
)
WRITES_FOR = {
    "booked": {"book_grooming", "reschedule_booking"},
    "cancelled": {"cancel_booking"},
    "rescheduled": {"reschedule_booking"},
    "change": {"book_grooming", "cancel_booking", "reschedule_booking"},
}
DONE_STATUSES = ("ok", "already_done")


@dataclass(frozen=True)
class Claim:
    kind: str  # booked | cancelled | rescheduled | change
    form: str  # action | state
    sentence: str


def find_claims(text: str) -> list[Claim]:
    """The claims of a completed change in a reply, sentence by sentence."""
    found: list[Claim] = []
    for sentence in SENTENCE.split(text.strip()):
        sentence = sentence.strip()
        if not sentence or NOT_A_CLAIM.search(sentence):
            continue
        for kind, form, pattern in CLAIMS:
            if pattern.search(sentence):
                found.append(Claim(kind, form, sentence))
                break
    return found


def writes_done(trace: Sequence[ToolCallRecord]) -> set[str]:
    """The write tools that succeeded in this turn."""
    return {t.tool for t in trace if t.kind == "write" and t.status in DONE_STATUSES}


def earlier_writes(state: ConversationState) -> set[str]:
    """The write tools that were completed earlier in the session (the saved state)."""
    return {
        str(a.get("tool", ""))
        for a in state.completed_actions
        if a.get("status", "ok") in DONE_STATUSES
    }


def unsupported_claims(
    reply: str, trace: Sequence[ToolCallRecord], state: ConversationState
) -> list[Claim]:
    """The claims of `reply` that neither this turn's tools nor the saved state support."""
    now, before = writes_done(trace), earlier_writes(state)
    missing = []
    for claim in find_claims(reply):
        wanted = WRITES_FOR[claim.kind]
        if wanted & now or (claim.form == "state" and wanted & before):
            continue
        missing.append(claim)
    return missing


def honest_reply(trace: Sequence[ToolCallRecord], state: ConversationState) -> str:
    """What is really the case, to replace a reply with an unsupported claim."""
    pending = state.pending_action
    if pending is not None and pending.is_awaiting:
        return (
            "I have not made any change yet. I am waiting for your yes or no on: "
            f"{pending.summary}."
        )
    failed = [
        t for t in trace if t.kind == "write" and t.status not in DONE_STATUSES and t.error_code
    ]
    if failed:
        return honest_failure(failed[-1].error_code, failed[-1].message)
    return (
        "I have not made any change. Nothing is booked, cancelled or moved until I propose it "
        "and you confirm. What would you like to do?"
    )


@runtime_checkable
class ClaimVerifier(Protocol):
    def verify(
        self,
        reply: str,
        trace: Sequence[ToolCallRecord],
        state: ConversationState,
        ctx: CallContext,
    ) -> str: ...


class PassThroughVerifier:
    """No verifier: the drafted reply is sent as it is (the 'without verifier' arm, no events)."""

    def verify(
        self,
        reply: str,
        trace: Sequence[ToolCallRecord],
        state: ConversationState,
        ctx: CallContext,
        source: str = "model",
    ) -> str:
        return reply


@dataclass(frozen=True)
class ClaimVerdict:
    reply: str
    claims: tuple[str, ...]
    unsupported: tuple[str, ...]
    action: str  # skip | pass | replace


class ClaimGuard:
    """Finds claims in model-drafted replies and replaces the unsupported ones (enforce=True)."""

    def __init__(self, logger: AuditLogger | None = None, *, enforce: bool = True) -> None:
        self._logger = logger
        self.enforce = enforce

    def inspect(
        self,
        reply: str,
        trace: Sequence[ToolCallRecord],
        state: ConversationState,
        ctx: CallContext,
        source: str = "model",
    ) -> ClaimVerdict:
        if source != "model":  # code wrote it from tool results
            return ClaimVerdict(reply, (), (), "skip")
        claims = find_claims(reply)
        bad = unsupported_claims(reply, trace, state)
        kinds, bad_kinds = tuple(c.kind for c in claims), tuple(c.kind for c in bad)
        if bad and self.enforce:
            return ClaimVerdict(honest_reply(trace, state), kinds, bad_kinds, "replace")
        return ClaimVerdict(reply, kinds, bad_kinds, "pass")

    def verify(
        self,
        reply: str,
        trace: Sequence[ToolCallRecord],
        state: ConversationState,
        ctx: CallContext,
        source: str = "model",
    ) -> str:
        verdict = self.inspect(reply, trace, state, ctx, source)
        if self._logger is not None and verdict.action != "skip":
            log = BoundLogger(
                self._logger,
                run_id=ctx.run_id,
                session_id=ctx.session_id,
                turn_id=ctx.turn_id,
                customer_id=ctx.customer_id,
            )
            log.event(
                "claim_check",
                ok=not verdict.unsupported,
                claims=list(verdict.claims),
                unsupported=list(verdict.unsupported),
                action=verdict.action,
                enforce=self.enforce,
                writes=sorted(writes_done(trace)),
                drafted=reply if verdict.unsupported else "",
            )
        return verdict.reply
