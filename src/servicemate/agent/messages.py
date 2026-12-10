"""Customer-facing texts that code writes itself (no LLM): confirmations, honest failures, safe replies.

Replies about changes are built from tool results, so they cannot claim more than a tool confirmed.
"""

from __future__ import annotations

from typing import Any

SAFE_SHORTEN = (
    "Your message is too long for me to handle in one go. "
    "Could you shorten it and restate the key details (pet, service, date and time)?"
)
SAFE_LLM_DOWN = (
    "I am having trouble reaching my language model right now, so I could not process that. "
    "Nothing was changed. Please try again in a moment."
)
SAFE_INVALID_OUTPUT = (
    "Sorry, I could not work out how to handle that. Nothing was changed. "
    "Could you rephrase your request?"
)
SAFE_STEP_LIMIT = (
    "I could not finish this request in the steps I am allowed. Nothing was changed. "
    "Could you tell me the pet, the service and the day you want, or contact the centre?"
)
SAFE_REPEATED = (
    "I seem to be going in circles with this request, so I stopped. Nothing was changed. "
    "Could you rephrase it or give me more detail?"
)

_FAILURES = {
    "SLOT_TAKEN": "That slot was just taken by someone else, so nothing was booked. Would you like me to look for other times?",
    "PET_NOT_FOUND": "I could not find that pet on your account. Nothing was changed.",
    "NOT_OWNED": "I could not find that on your account. Nothing was changed.",
    "PAST_DATE": "That date has already passed. Nothing was changed. Which day would you like instead?",
    "CLOSED_DAY": "The centre is closed on that day. Nothing was changed. Which day would you like instead?",
    "ONE_BOOKING_PER_PET_DAY": "That pet already has a booking that day. Nothing was changed. Would you like to reschedule it instead?",
    "VACCINATION_REQUIRED": "The centre needs a valid vaccination record before grooming. Please speak to the centre staff. Nothing was booked.",
    "DURATION_MISMATCH": "That service would run past closing time. Nothing was changed. Would you like an earlier slot?",
    "BOOKING_NOT_FOUND": "I could not find that booking. Nothing was changed.",
    "NOT_UPCOMING": "Only upcoming bookings can be changed. Nothing was changed.",
    "CONFIRM_EXPIRED": "That confirmation expired, so nothing was changed. Tell me again what you would like and I will set it up.",
    "CONFIRM_INVALID": "I could not match that confirmation to a pending request. Nothing was changed.",
    "TIMEOUT": "The booking system did not answer in time, so I cannot confirm that anything changed. Please check with the centre or try again in a moment.",
    "DB_LOCKED": "The booking system was busy, so I cannot confirm that anything changed. Please check with the centre or try again in a moment.",
    "INTERNAL": "The booking system had a problem, so I cannot confirm that anything changed. Please check with the centre or try again in a moment.",
}


def confirmation_text(summary: str) -> str:
    return f"I can do this: {summary}. Please reply yes to confirm or no to cancel."


def honest_failure(code: str, message: str = "") -> str:
    if code in _FAILURES:
        return _FAILURES[code]
    detail = f" ({message})" if message else ""
    return f"I could not complete that request{detail}. Nothing was changed."


def describe_booking(booking: dict[str, Any]) -> str:
    return (
        f"{booking.get('pet_name', 'your pet')}'s "
        f"{str(booking.get('service_type', 'visit')).replace('_', ' ')} on {booking.get('date', '?')} "
        f"at {booking.get('start', '?')} with {booking.get('groomer', 'our groomer')} "
        f"(booking {booking.get('booking_id', '?')})"
    )


def already_done_text(data: dict[str, Any]) -> str:
    booking = data.get("booking")
    if isinstance(booking, dict):
        return f"That was already done, so I made no second change: {describe_booking(booking)}."
    return "That was already done, so I made no second change."


_SUCCESS = {
    "book_grooming": "Done. Your booking is confirmed",
    "cancel_booking": "Done. Your booking is cancelled",
    "reschedule_booking": "Done. Your booking has been moved",
}


def success_text(tool: str, data: dict[str, Any]) -> str:
    """Built from the tool result, so it never claims more than the tool returned."""
    head = _SUCCESS.get(tool, "Done")
    booking = data.get("booking")
    if isinstance(booking, dict):
        return f"{head}: {describe_booking(booking)}."
    return f"{head}."
