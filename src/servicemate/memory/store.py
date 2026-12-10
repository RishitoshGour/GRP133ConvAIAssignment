"""Memory contract (C2): consented facts per customer. Implemented for real by M3."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class Fact:
    fact_id: str
    customer_id: str
    kind: str  # "semantic" (preferences) | "pet" | "episodic" (past events)
    key: str
    value: str
    pet_id: str | None = None
    source_session: str = ""
    created_at: str = ""
    updated_at: str = ""
    importance: float = 0.5
    consent_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Fact:
        return cls(**data)

    def describe(self) -> str:
        label = self.key.replace("_", " ").capitalize()
        owner = f" (pet {self.pet_id})" if self.pet_id else ""
        return f"{label}{owner}: {self.value}"


@dataclass
class Candidate:
    """A fact the assistant wants to save; it is stored only after the customer says yes."""

    candidate_id: str
    customer_id: str
    fact: Fact
    question: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "customer_id": self.customer_id,
            "fact": self.fact.to_dict(),
            "question": self.question,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Candidate:
        return cls(
            candidate_id=data["candidate_id"],
            customer_id=data["customer_id"],
            fact=Fact.from_dict(data["fact"]),
            question=data.get("question", ""),
        )


@dataclass
class Selector:
    """Which facts to forget. Everything unset matches nothing unless everything=True."""

    key: str | None = None
    pet_id: str | None = None
    kind: str | None = None
    fact_ids: tuple[str, ...] = ()
    everything: bool = False

    def matches(self, fact: Fact) -> bool:
        if self.everything:
            return True
        if self.fact_ids:
            return fact.fact_id in self.fact_ids
        if self.key is None and self.pet_id is None and self.kind is None:
            return False
        return (
            (self.key is None or fact.key == self.key)
            and (self.pet_id is None or fact.pet_id == self.pet_id)
            and (self.kind is None or fact.kind == self.kind)
        )


@dataclass
class ForgetReport:
    removed: int
    derived_cleared: dict[str, int] = field(
        default_factory=dict
    )  # index, summary, state, transcript
    audit_ok: bool = True  # forget_audit found no residue in any store
    notes: list[str] = field(default_factory=list)


@runtime_checkable
class MemoryStore(Protocol):
    def propose(self, customer_id: str, fact: Fact) -> Candidate: ...

    def save(self, candidate_id: str) -> Fact: ...  # after consent; upsert on (customer, pet, key)

    def discard(self, candidate_id: str) -> None: ...  # consent refused: nothing is stored

    def retrieve(self, customer_id: str, query: str, budget_tokens: int) -> list[Fact]: ...

    def list_all(self, customer_id: str) -> list[Fact]: ...

    def forget(self, customer_id: str, selector: Selector) -> ForgetReport: ...
