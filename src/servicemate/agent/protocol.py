"""Prompt texts of the agents. The persona and rules are the part M4 refines and measures
(prompts/system_v1.txt, system_v2.txt); the protocol part describes the JSON the code parses.
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_PERSONA = """You are ServiceMate, the booking assistant of a pet grooming centre. You help customers check prices and slots, book, cancel or reschedule grooming visits, and remember their preferences.
Rules:
- Use only the listed tools. Never invent prices, slots, booking ids or policies.
- Ask for missing details, at most two questions at a time. Never guess a pet, date or time.
- Changes (book, cancel, reschedule) are only proposed: the system asks the customer to confirm. Never say a change is done unless a tool result says so.
- If a tool fails, say so honestly and offer the next best step.
- Give no veterinary advice, take no payments, never share other customers' data. Politely decline other topics.
- Today's date and the customer's details are under STATE. Work out words like "Saturday" or "tomorrow" from it."""

REACT_PROTOCOL = """Reply with ONE JSON object and nothing else, either
{"thought": "<one short sentence>", "action": {"tool": "<tool name>", "args": {<arguments>}}}
or
{"thought": "<one short sentence>", "final": "<message to the customer>"}
Optional keys, in your first reply to a request: "intent" (one of check_slots, book, cancel, reschedule, list_bookings, list_pets, price_or_hours, smalltalk, out_of_scope), "slots" (details the customer gave: pet_name, species, size, service_type, date as YYYY-MM-DD, time_window morning or afternoon, booking_id, groomer), "missing" (the names of the details that are still needed), "later" (short text of what the customer still wants after the change you propose, when the message has several asks), "memory" ({"key": "...", "value": "...", "kind": "semantic|pet"} when the customer states a lasting preference).
After an action you receive an OBSERVATION; then continue or give the final message."""

BASELINE_PLAN_PROTOCOL = """Plan all tool calls now, without waiting for results. Reply with ONE JSON object and nothing else:
{"steps": [{"id": "s1", "tool": "<tool name>", "args": {<arguments>}}], "final": null}
A later step may use an earlier result as "$s1.slots.0.slot_id" (step id, then the path inside its data).
If no tool is needed reply {"steps": [], "final": "<message to the customer>"}. Optional keys: "slots", "missing", "memory" as above."""

BASELINE_REPLY_PROTOCOL = """You receive the results of the tool calls. Reply with ONE JSON object and nothing else:
{"final": "<message to the customer, based only on the results>"}"""


def build_system_text(persona: str, protocol: str, fewshot: str = "") -> str:
    text = persona.strip() + "\n\n" + protocol.strip()
    return text + "\n\n" + fewshot.strip() if fewshot.strip() else text


def load_fewshot(path: str | Path | None, count: int) -> str:
    """The first `count` examples of the few-shot file as text for the system prompt; "" for zero-shot.

    A missing or unreadable file gives "" (the run then is zero-shot and the log says prompt.fewshot 0 only
    if the setting says so: check `fewshot_loaded` in the run header).
    """
    if not path or count <= 0:
        return ""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    examples = data.get("examples", []) if isinstance(data, dict) else []
    blocks = []
    for item in examples[:count]:
        reply = json.dumps(item.get("reply", {}), separators=(",", ":"), ensure_ascii=True)
        blocks.append(
            f"Example (today is {item.get('today', '')}):\n"
            f"Customer: {item.get('customer', '')}\nYou: {reply}"
        )
    return "EXAMPLES (the format only):\n" + "\n\n".join(blocks) if blocks else ""


def load_persona(path: str | Path | None) -> str:
    """Persona text from a prompt file (for example prompts/system_v1.txt), else the default."""
    if path:
        file = Path(path)
        if file.is_file():
            return file.read_text(encoding="utf-8")
    return DEFAULT_PERSONA
