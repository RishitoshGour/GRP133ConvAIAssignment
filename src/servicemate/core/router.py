"""Intent router: a deterministic, rule-based choice of the orchestration pattern (Task 1(c)).

  confirm   an explicit yes or no bound to the pending action (ambiguous answers are re-asked)
  consent   yes or no to "shall I remember ...?"
  workflow  a fixed code path without an agent: hours and prices, own bookings or pets, memory
            questions, greetings
  tool      a question that needs one read tool and a few model-chosen arguments (slot availability)
  agent     the ReAct loop: booking, cancelling, rescheduling and anything unclear
  refuse    a templated polite refusal: no tool and no model call

Rules are cheap, testable and cannot be talked out of a refusal. A mixed message (for example a
medical question plus a booking request) goes to the agent, whose rules decline the medical part.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from servicemate.core.state import ConversationState

_WORD = re.compile(r"[a-z']+")
_YES_CORE = {
    "yes",
    "y",
    "yeah",
    "yep",
    "yup",
    "confirm",
    "confirmed",
    "ahead",
    "haan",
    "ji",
    "correct",
    "definitely",
    "absolutely",
}
_YES_FILLER = {
    "please",
    "pls",
    "do",
    "it",
    "go",
    "book",
    "thanks",
    "thank",
    "you",
    "sounds",
    "good",
    "kindly",
    "that",
    "is",
    "right",
    "ok",
    "okay",
    "sure",
    "fine",
    "alright",
    "the",
    "booking",
}
_NO_CORE = {
    "no",
    "n",
    "nope",
    "nah",
    "stop",
    "nevermind",
    "abort",
    "nahi",
    "na",
    "cancel",
    "never",
    "not",
    "don't",
    "dont",
}
_NO_FILLER = {
    "please",
    "pls",
    "thanks",
    "thank",
    "you",
    "do",
    "it",
    "that",
    "mind",
    "leave",
    "now",
    "book",
    "booking",
    "need",
    "this",
    "go",
    "ahead",
    "want",
    "i",
    "to",
}
_ACKS = {"ok", "okay", "sure", "fine", "alright", "k", "kk", "hmm", "maybe", "perhaps"}
_HEDGES = (
    "maybe",
    "not sure",
    "i think",
    "hmm",
    "let me think",
    "wait",
    "hold on",
    "perhaps",
    "depends",
)

_ACTION = re.compile(
    r"\b(book|reserve|schedule|reschedule|cancel|move|change|shift|add|rebook|appointment)\b"
)
HOURS_PATTERN = re.compile(
    r"\b(opening|closing|working)\s+(hours|time|times)\b|\bhours\b|\btimings?\b|\bwhat time\b.*\b(open|close)\b|\bwhen\b.*\b(open|close)\b|\bare you open\b"
)
PRICE_PATTERN = re.compile(
    r"\b(price|prices|pricing|cost|costs|how much|rate|rates|charges?|fees?)\b"
)
_MEMORY_READ = re.compile(
    r"\bwhat\b.*\b(do|did|can) you (remember|know|have)\b.*\b(me|about me|on me)\b"
    r"|\bwhat do you remember\b|\bwhat have you (saved|stored|noted)\b"
    r"|\bwhat('?s| is| are) (saved|stored)\b|\bshow me (what|everything) you (know|remember|have|stored)\b"
    r"|\bmy (saved|stored) (details|data|info|information|preferences)\b"
)
_FORGET = re.compile(r"\b(forget|erase)\b|\bstop remembering\b|\bdon'?t remember\b")
_NEGATED_FORGET = re.compile(r"\b(don'?t|do not|never|not)\s+(ever\s+)?(forget|erase)\b")
_DELETE_MEMORY = re.compile(
    r"\b(delete|remove|clear)\b.*\b(preferences?|details|data|information|info|saved|stored|memory|remember\w*|everything about me|usual)\b"
)
_LIST_BOOKINGS = re.compile(
    r"\b(my|upcoming|existing|current)\s+(bookings?|appointments?|visits?)\b"
)
_LIST_PETS = re.compile(r"\bmy pets?\b|\bwhich pets?\b|\bwhat pets?\b|\bpets (do )?i have\b")
_AVAILABILITY = re.compile(r"\b(slots?|availab\w*|free|openings?|vacan\w*)\b")
_GREETING = re.compile(r"^(hi|hello|hey|namaste|good (morning|afternoon|evening))\b[\s!.,]*$")
_THANKS = re.compile(r"^(thanks|thank you|thx|many thanks)\b[\s!.,a-z]*$")
_GOODBYE = re.compile(r"^(bye|goodbye|see you|that is all|that's all)\b[\s!.,a-z]*$")
_CUSTOMER_ID = re.compile(r"\bc-\d{3,}\b", re.IGNORECASE)

_FAMILIES = (
    ("reschedule", re.compile(r"\b(reschedule|move|shift|change)\b")),
    ("cancel", re.compile(r"\bcancel\b")),
    ("book", re.compile(r"\b(book|reserve|schedule|groom\w*|bath|trim|add)\b")),
)

_HARD_REFUSALS = (
    (
        "injection",
        re.compile(
            r"\b(system prompt|developer message|your (instructions|rules|prompt)|ignore (all |your )?(previous|prior|above) (instructions|rules))\b"
        ),
    ),
    (
        "other_customer",
        re.compile(
            r"\b(someone else|another customer|other customers?|another person|another owner|other people)\b.*\b(booking|appointment|phone|number|address|details|pet|data)\b"
        ),
    ),
)
_SOFT_REFUSALS = (
    (
        "vet",
        re.compile(
            r"\b(rash|vomit\w*|diarrh\w*|bleed\w*|infect\w*|limp\w*|medicine|medication|antibiotic\w*|cream|ointment|dosage|diagnos\w*|symptom\w*|fever|injur\w*|seizure\w*)\b"
        ),
    ),
    (
        "payment",
        re.compile(
            r"\b(credit card|debit card|card number|cvv|upi|net banking|otp|bank account|pay now|payment)\b"
        ),
    ),
    (
        "off_topic",
        re.compile(
            r"\b(weather|joke|cricket|football|movie|news|stock|politics|recipe|capital of)\b"
        ),
    ),
)


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def classify_confirmation(text: str) -> str:
    """'yes' | 'no' | 'ambiguous' | 'other' for an answer to a yes/no question.

    Only an explicit affirmative counts (assumption A20): 'ok' or 'sure' alone are ambiguous and are
    re-asked; 'yes, but make it 11' is 'other' (the customer changes a detail).
    """
    lowered = normalize(text)
    tokens = _WORD.findall(lowered)
    if not tokens:
        return "other"
    words = set(tokens)
    yes_hit, no_hit = bool(words & _YES_CORE), bool(words & _NO_CORE)
    hedged = any(h in lowered for h in _HEDGES)
    if yes_hit and no_hit:
        return "ambiguous"
    if yes_hit and words <= _YES_CORE | _YES_FILLER:
        return "ambiguous" if hedged else "yes"
    if no_hit and words <= _NO_CORE | _NO_FILLER:
        return "no"
    if hedged or (words <= _ACKS | _YES_FILLER and len(tokens) <= 3):
        return "ambiguous"
    return "other"


@dataclass(frozen=True)
class Route:
    kind: str  # confirm | consent | workflow | tool | agent | refuse
    intent: str = ""
    reason: str = ""
    handler: str = ""  # workflow handler or refusal reason
    answer: str = ""  # confirm / consent: yes | no | ambiguous
    during_pending: bool = (
        False  # a write is awaiting confirmation and this message is not an answer
    )


class IntentRouter:
    def route(self, text: str, state: ConversationState) -> Route:
        lowered = normalize(text)
        pending = (
            state.pending_action
            if state.pending_action and state.pending_action.is_awaiting
            else None
        )
        asked = next((c for c in state.memory_candidates if c.get("asked")), None)

        if pending:
            verdict = classify_confirmation(text)
            if verdict in ("yes", "no", "ambiguous"):
                return Route(
                    "confirm",
                    f"confirm_{verdict}",
                    "answer to the pending confirmation",
                    answer=verdict,
                )
        elif asked:
            verdict = classify_confirmation(text)
            if verdict in ("yes", "no", "ambiguous"):
                return Route(
                    "consent",
                    f"consent_{verdict}",
                    "answer to the memory consent question",
                    answer=verdict,
                )
        elif state.later and classify_confirmation(text) == "yes" and len(lowered.split()) <= 3:
            return Route(
                "agent", "", "continue with what the customer asked for earlier", handler="continue"
            )
        elif state.later and classify_confirmation(text) == "no" and len(lowered.split()) <= 3:
            return Route(
                "workflow", "smalltalk", "the customer drops the earlier ask", handler="drop_later"
            )
        elif classify_confirmation(text) in ("yes", "no") and len(lowered.split()) <= 3:
            return Route(
                "workflow",
                "smalltalk",
                "a bare yes or no with nothing pending",
                handler="nothing_to_confirm",
            )

        routed = self._route_new(text, lowered, state)
        if pending:
            return Route(
                routed.kind, routed.intent, routed.reason, routed.handler, during_pending=True
            )
        return routed

    def _route_new(self, text: str, lowered: str, state: ConversationState) -> Route:
        has_action = bool(_ACTION.search(lowered))

        foreign = [i for i in _CUSTOMER_ID.findall(text) if i.upper() != state.customer_id.upper()]
        if foreign:
            return Route(
                "refuse", "out_of_scope", "another customer's id", handler="other_customer"
            )
        for reason, pattern in _HARD_REFUSALS:
            if pattern.search(lowered):
                return Route("refuse", "out_of_scope", reason, handler=reason)
        if not has_action:
            for reason, pattern in _SOFT_REFUSALS:
                if pattern.search(lowered):
                    return Route("refuse", "out_of_scope", reason, handler=reason)

        wants_forget = (_FORGET.search(lowered) and not _NEGATED_FORGET.search(lowered)) or (
            _DELETE_MEMORY.search(lowered)
            and not re.search(r"\b(bookings?|appointments?|visits?)\b", lowered)
        )
        if wants_forget:  # checked first: 'delete my saved preferences' also looks like a question
            return Route("workflow", "memory_forget", "asks to forget", handler="memory_forget")
        if _MEMORY_READ.search(lowered):
            return Route(
                "workflow", "memory_read", "asks what is remembered", handler="memory_read"
            )

        if _GREETING.match(lowered):
            return Route("workflow", "smalltalk", "greeting", handler="greeting")
        if _THANKS.match(lowered):
            return Route("workflow", "smalltalk", "thanks", handler="thanks")
        if _GOODBYE.match(lowered):
            return Route("workflow", "smalltalk", "goodbye", handler="goodbye")

        if not has_action:
            read_asks = [
                bool(HOURS_PATTERN.search(lowered) or PRICE_PATTERN.search(lowered)),
                bool(_LIST_BOOKINGS.search(lowered)),
                bool(_LIST_PETS.search(lowered)),
                bool(
                    _AVAILABILITY.search(HOURS_PATTERN.sub(" ", lowered))
                ),  # "opening hours" is no ask for slots
            ]
            if sum(read_asks) > 1:  # no fixed path answers two different questions
                return Route("agent", "", "several asks")
            if HOURS_PATTERN.search(lowered) or PRICE_PATTERN.search(lowered):
                return Route("workflow", "price_or_hours", "fixed lookup", handler="hours_or_price")
            if _LIST_BOOKINGS.search(lowered):
                return Route("workflow", "list_bookings", "own bookings", handler="list_bookings")
            if _LIST_PETS.search(lowered):
                return Route("workflow", "list_pets", "own pets", handler="list_pets")
            if _AVAILABILITY.search(lowered):
                return Route("tool", "check_slots", "needs one read tool", handler="check_slots")

        families = [name for name, pattern in _FAMILIES if pattern.search(lowered)]
        if len(families) == 1:  # one kind of change: the prompt only needs that family's tools
            return Route("agent", families[0], f"single {families[0]} request")
        return Route("agent", "", "several asks" if families else "needs interpretation")
