"""Redaction of personal details before anything is written to the log (Task 4(d), contract C3).

What is removed from the free-text fields of an event (REDACTED_FIELDS: text, reply, user_text, tool_args,
thought, drafted, key, keys, errors, warnings):

  * e-mail addresses, phone numbers, payment card numbers, street addresses, PIN codes
  * customer ids (C-101): the log keeps only a salted hash in `customer_hash`
  * names of customers and pets: a `Redactor` knows the names of the synthetic data (and any extra names)

Dates, slot ids, booking ids, pet ids and prices are not personal and stay, so the log can still be read and the
report numbers can still be traced. `scan_text` is the check that runs over a finished log (CI and
`python -m servicemate log check`): it applies the same patterns and reports what is still there.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
PHONE = re.compile(
    r"(?<![\w-])(?:"
    r"\+\d{1,3}[\s-]?\d{2,5}[\s-]?\d{3,6}(?:[\s-]?\d{2,5})?"  # international, for example +91 00000 12345
    r"|(?:91[\s-]?)?[6-9]\d{9}"  # Indian mobile number, with or without 91
    r"|\d{5}[\s-]\d{5}"  # 98765 43210
    r")(?![\w-])"
)
CARD = re.compile(r"(?<![\w-])(?:\d[ -]?){13,19}(?![\w-])")
PIN_CODE = re.compile(r"\b(?:pin(?:\s?code)?|zip)\s*[:\-]?\s*\d{6}\b", re.IGNORECASE)
ADDRESS = re.compile(
    r"\b\d{1,4}[A-Za-z]?(?:/\d+)?,?\s+(?:[A-Z][\w.]*\s+){1,4}"
    r"(?:Road|Rd\.?|Street|St\.?|Lane|Ln\.?|Avenue|Ave\.?|Nagar|Colony|Layout|Cross|Main|Marg|"
    r"Apartments?|Society|Enclave|Park)\b"
)
CUSTOMER_ID = re.compile(r"\bC-\d{3,}\b")

# pattern, placeholder; the order matters (card numbers before phone numbers)
PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("email", EMAIL, "[EMAIL]"),
    ("card", CARD, "[CARD]"),
    ("phone", PHONE, "[PHONE]"),
    ("pin_code", PIN_CODE, "[PIN]"),
    ("address", ADDRESS, "[ADDRESS]"),
    ("customer_id", CUSTOMER_ID, "[CUSTOMER_ID]"),
)


def _name_pattern(names: Iterable[str]) -> re.Pattern[str] | None:
    words = sorted({n.strip() for n in names if n and len(n.strip()) >= 3}, key=len, reverse=True)
    if not words:
        return None
    # not \b: an underscore is a word character, so \b would miss a name inside a memory key such as
    # bruno_sensitive_skin
    return re.compile(
        r"(?<![A-Za-z])(?:" + "|".join(re.escape(w) for w in words) + r")(?![A-Za-z])",
        re.IGNORECASE,
    )


class Redactor:
    """Replaces personal details in text and in nested values (dicts, lists) by placeholders."""

    def __init__(self, owners: Iterable[str] = (), pets: Iterable[str] = ()) -> None:
        owner_words: set[str] = set()
        for full in owners:
            owner_words.add(full)
            owner_words.update(full.split())  # first and last name alone are personal too
        self.owners = frozenset(owner_words)
        self.pets = frozenset(pets)
        self._owner_re = _name_pattern(self.owners)
        self._pet_re = _name_pattern(self.pets)

    @classmethod
    def default(cls, extra_owners: Iterable[str] = (), extra_pets: Iterable[str] = ()) -> Redactor:
        """The names of the synthetic data of the grooming centre (db/seed.py) plus any extra names."""
        from servicemate.db import seed

        owners = [name for _, name in seed.FIXED_CUSTOMERS]
        owners += [f"{a} {b}" for a in seed.FIRST_NAMES for b in seed.LAST_NAMES]
        pets = [row[2] for row in seed.FIXED_PETS] + list(seed.PET_NAMES)
        return cls([*owners, *extra_owners], [*pets, *extra_pets])

    def text(self, value: str) -> str:
        for _, pattern, placeholder in PATTERNS:
            value = pattern.sub(placeholder, value)
        if self._owner_re is not None:
            value = self._owner_re.sub("[NAME]", value)
        if self._pet_re is not None:
            value = self._pet_re.sub("[PET]", value)
        return value

    def value(self, obj: Any) -> Any:
        """Redact every string inside obj; keys, numbers, booleans and None stay as they are."""
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, dict):
            return {k: self.value(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self.value(v) for v in obj]
        return obj

    def scan(self, value: str) -> list[str]:
        """Kinds of personal detail still present in value (empty when clean)."""
        found = [kind for kind, pattern, _ in PATTERNS if pattern.search(value)]
        if self._owner_re is not None and self._owner_re.search(value):
            found.append("owner_name")
        if self._pet_re is not None and self._pet_re.search(value):
            found.append("pet_name")
        return found


def scan_text(value: str, redactor: Redactor | None = None) -> list[str]:
    return (redactor or Redactor()).scan(value)
