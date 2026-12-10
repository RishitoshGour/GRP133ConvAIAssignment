"""Ranking of memory facts for retrieval (Task 4(c)).

The proposed ranking (C, hybrid structured plus recency) scores a fact as

    score = 0.5 * relevance + 0.3 * exp(-days_since_update / 30) + 0.2 * importance

Two alternatives are kept for the comparison: A, recency only, and B, cosine similarity of embeddings (a
hashing embedder that needs no download, or all-MiniLM-L6-v2 when sentence-transformers is installed).
Every ranker returns all facts, best first; the store packs the top k into the token budget.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from servicemate.memory.store import Fact

_WORD = re.compile(r"[a-z0-9]+")
STOP_WORDS = frozenset(
    "a an the i me my you your do does did is are was were to of and or in on at for with it this that "
    "please can could would what which who how when about like want need be have has had will shall so "
    "just also now not no yes".split()
)


def stem(word: str) -> str:
    """A very small stemmer: mornings -> morn, preferred -> prefer, slots -> slot."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[: -len(suffix)]
            if word[-1] == word[-2] and word[-1] not in "lsz":  # preferr -> prefer, slott -> slot
                word = word[:-1]
            return word
    return word


def tokens(text: str) -> set[str]:
    words = _WORD.findall(text.lower().replace("_", " "))
    return {stem(w) for w in words if w not in STOP_WORDS}


_HABIT = "usual same again before last prefer like".split()
_TOPIC_WORDS: dict[str, list[str]] = {
    "preferred_groomer": ["groomer", "groom", *_HABIT],
    "preferred_time": [
        "time",
        "morning",
        "afternoon",
        "evening",
        "early",
        "late",
        "slot",
        "when",
        *_HABIT,
    ],
    "preferred_slot": ["time", "morning", "afternoon", "evening", "slot", "groomer", *_HABIT],
    "contact_preference": [
        "contact",
        "call",
        "whatsapp",
        "message",
        "sms",
        "email",
        "phone",
        "reach",
        "remind",
        "reminder",
    ],
    "sensitivities": [
        "sensitive",
        "skin",
        "allergy",
        "allergic",
        "afraid",
        "nervous",
        "scared",
        "dryer",
        "shy",
        "anxious",
        "gentle",
        "calm",
        "care",
        "groom",
        "bath",
    ],
    "coat": ["coat", "fur", "hair", "groom", "bath", "shed"],
    "breed": ["breed", "size", "weight"],
}
TOPIC_TOKENS: dict[str, frozenset[str]] = {
    key: frozenset(stem(w) for w in words) for key, words in _TOPIC_WORDS.items()
}


def relevance(fact: Fact, query_tokens: set[str]) -> float:
    """0 to 1: words shared with the fact (two shared words are enough), or a known topic of its key."""
    if not query_tokens:
        return 0.0
    shared = len(query_tokens & tokens(f"{fact.key} {fact.value}"))
    lexical = min(1.0, shared / 2.0)
    topic = 1.0 if query_tokens & TOPIC_TOKENS.get(fact.key, frozenset()) else 0.0
    return max(lexical, topic)


def recency(updated_at: str, now: datetime | None, decay_days: float = 30.0) -> float:
    """exp(-age / decay_days); 0.5 when the age is unknown."""
    if now is None or not updated_at:
        return 0.5
    try:
        then = datetime.fromisoformat(updated_at)
    except ValueError:
        return 0.5
    age_days = max(0.0, (now - then).total_seconds() / 86400.0)
    return math.exp(-age_days / decay_days)


@dataclass(frozen=True)
class RankingWeights:
    relevance: float = 0.5
    recency: float = 0.3
    importance: float = 0.2
    decay_days: float = 30.0

    def score(self, rel: float, rec: float, imp: float) -> float:
        return self.relevance * rel + self.recency * rec + self.importance * imp


@dataclass(frozen=True)
class ScoredFact:
    fact: Fact
    score: float
    relevance: float = 0.0
    recency: float = 0.0
    importance: float = 0.0


class Ranker(Protocol):
    name: str

    def rank(
        self,
        facts: Sequence[Fact],
        query: str,
        now: datetime | None,
        vectors: Mapping[str, Sequence[float]] | None = None,
    ) -> list[ScoredFact]: ...


def _best_first(scored: list[ScoredFact]) -> list[ScoredFact]:
    return sorted(scored, key=lambda s: (-s.score, -s.importance, s.fact.key, s.fact.fact_id))


class HybridRanker:
    """C: structured relevance plus recency plus importance (the proposed ranking)."""

    name = "hybrid"

    def __init__(self, weights: RankingWeights | None = None) -> None:
        self.weights = weights or RankingWeights()

    def rank(
        self,
        facts: Sequence[Fact],
        query: str,
        now: datetime | None,
        vectors: Mapping[str, Sequence[float]] | None = None,
    ) -> list[ScoredFact]:
        query_tokens = tokens(query)
        scored = []
        for fact in facts:
            rel = relevance(fact, query_tokens)
            rec = recency(fact.updated_at, now, self.weights.decay_days)
            scored.append(
                ScoredFact(
                    fact, self.weights.score(rel, rec, fact.importance), rel, rec, fact.importance
                )
            )
        return _best_first(scored)


class RecencyRanker:
    """A: the most recently updated facts first, whatever the question is."""

    name = "recency"

    def __init__(self, decay_days: float = 30.0) -> None:
        self.decay_days = decay_days

    def rank(
        self,
        facts: Sequence[Fact],
        query: str,
        now: datetime | None,
        vectors: Mapping[str, Sequence[float]] | None = None,
    ) -> list[ScoredFact]:
        scored = []
        for fact in facts:
            rec = recency(fact.updated_at, now, self.decay_days)
            scored.append(ScoredFact(fact, rec, 0.0, rec, fact.importance))
        return _best_first(scored)


# -- embeddings ------------------------------------------------------------------------------------
class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class EmbedderUnavailable(RuntimeError):
    pass


class HashingEmbedder:
    """Bag of stemmed words and character trigrams hashed into a fixed vector; no download, deterministic."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _add(self, vector: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        number = int.from_bytes(digest, "big")
        sign = 1.0 if (number >> 63) & 1 else -1.0
        vector[number % self.dim] += sign * weight

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vector = [0.0] * self.dim
            for word in tokens(text):
                self._add(vector, "w:" + word, 1.0)
                padded = f"^{word}$"
                for i in range(len(padded) - 2):
                    self._add(vector, "t:" + padded[i : i + 3], 0.25)
            norm = math.sqrt(sum(v * v for v in vector))
            out.append([v / norm for v in vector] if norm else vector)
        return out


class SentenceTransformerEmbedder:
    """all-MiniLM-L6-v2 through the sentence-transformers package (not installed by default)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbedderUnavailable(
                "sentence-transformers is not installed (pip install sentence-transformers; "
                "the model is downloaded once)"
            ) from exc
        self.name = model_name
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(list(texts), normalize_embeddings=True)
        return [[float(x) for x in v] for v in vectors]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def fact_text(fact: Fact) -> str:
    return f"{fact.key.replace('_', ' ')} {fact.value}"


class EmbeddingRanker:
    """B: cosine similarity between the question and the fact text."""

    name = "embedding"

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or HashingEmbedder()

    def rank(
        self,
        facts: Sequence[Fact],
        query: str,
        now: datetime | None,
        vectors: Mapping[str, Sequence[float]] | None = None,
    ) -> list[ScoredFact]:
        if not facts:
            return []
        query_vector = self.embedder.embed([query])[0]
        missing = [f for f in facts if not vectors or f.fact_id not in vectors]
        computed = dict(
            zip((f.fact_id for f in missing), self.embedder.embed([fact_text(f) for f in missing]))
        )
        scored = []
        for fact in facts:
            vector = (vectors or {}).get(fact.fact_id) or computed[fact.fact_id]
            score = cosine(query_vector, vector)
            scored.append(ScoredFact(fact, score, score, 0.0, fact.importance))
        return _best_first(scored)


def make_ranker(name: str, weights: RankingWeights | None = None) -> Ranker:
    if name == "hybrid":
        return HybridRanker(weights)
    if name == "recency":
        return RecencyRanker((weights or RankingWeights()).decay_days)
    if name == "embedding":
        return EmbeddingRanker()
    raise ValueError(f"unknown memory.ranking '{name}' (use hybrid, recency or embedding)")
