import math
import sys
from datetime import datetime

import pytest

from servicemate.memory.ranking import (
    EmbedderUnavailable,
    EmbeddingRanker,
    HashingEmbedder,
    HybridRanker,
    RankingWeights,
    RecencyRanker,
    SentenceTransformerEmbedder,
    cosine,
    make_ranker,
    recency,
    relevance,
    stem,
    tokens,
)
from servicemate.memory.store import Fact

NOW = datetime(2026, 12, 7, 9, 0, 0)


def fact(key, value, *, days_ago=0.0, importance=0.5, fact_id=None, pet_id=None):
    from datetime import timedelta

    stamp = (NOW - timedelta(days=days_ago)).isoformat(timespec="seconds")
    return Fact(
        fact_id or f"f-{key}-{value[:6]}",
        "C-101",
        "semantic",
        key,
        value,
        pet_id=pet_id,
        updated_at=stamp,
        importance=importance,
    )


# -- the formula of the roadmap ---------------------------------------------------------------------
def test_the_worked_example_of_the_roadmap_gives_the_published_scores():
    weights = RankingWeights()
    score_a = weights.score(0.8, math.exp(-10 / 30), 0.9)
    score_b = weights.score(0.6, math.exp(-60 / 30), 0.5)
    assert score_a == pytest.approx(0.795, abs=0.001)
    assert score_b == pytest.approx(0.4406, abs=0.0005)
    assert score_a > score_b


def test_recency_decays_with_the_age_and_is_neutral_without_one():
    assert recency(NOW.isoformat(), NOW) == pytest.approx(1.0)
    thirty_days = datetime(2026, 11, 7, 9, 0, 0).isoformat()
    assert recency(thirty_days, NOW) == pytest.approx(math.exp(-1), abs=1e-6)
    assert recency("2027-01-01T00:00:00", NOW) == pytest.approx(1.0)  # a future stamp is not older
    assert recency("", NOW) == recency("not a date", NOW) == recency(NOW.isoformat(), None) == 0.5
    assert recency(thirty_days, NOW, decay_days=60) > recency(thirty_days, NOW, decay_days=10)


# -- text helpers -----------------------------------------------------------------------------------
def test_stemming_joins_plural_and_verb_forms_and_drops_stop_words():
    assert stem("mornings") == stem("morning") == "morn"
    assert stem("preferred") == "prefer" and stem("slots") == "slot" and stem("glass") == "glass"
    assert tokens("What is my preferred groomer?") == {"prefer", "groomer"}


def test_relevance_uses_shared_words_and_known_topics():
    groomer = fact("preferred_groomer", "Asha")
    assert relevance(groomer, tokens("which groomer do I like")) == 1.0  # topic of the key
    assert relevance(groomer, tokens("book the usual")) == 1.0  # a habit word
    assert relevance(groomer, tokens("what is the weather")) == 0.0
    note = fact("note", "afraid of dryers and loud noise")
    assert relevance(note, tokens("is she afraid of dryers")) == 1.0  # two shared words
    assert relevance(note, tokens("any dryers")) == 0.5  # one shared word
    assert relevance(note, set()) == 0.0


# -- the rankers ------------------------------------------------------------------------------------
def test_hybrid_puts_the_relevant_fact_first_and_breaks_ties_by_importance():
    facts = [
        fact("contact_preference", "WhatsApp", days_ago=1),
        fact("preferred_groomer", "Asha", days_ago=20),
        fact("preferred_time", "afternoon", days_ago=1, importance=0.9),
    ]
    ranked = HybridRanker().rank(facts, "which groomer do I like", NOW)
    assert ranked[0].fact.key == "preferred_groomer"
    assert ranked[0].relevance == 1.0 and 0 < ranked[0].recency < 1
    ties = HybridRanker().rank(
        [
            fact("a", "x", importance=0.2, fact_id="f1"),
            fact("b", "y", importance=0.8, fact_id="f2"),
        ],
        "nothing related",
        NOW,
    )
    assert [s.fact.fact_id for s in ties] == ["f2", "f1"]


def test_hybrid_lets_a_recent_fact_beat_an_old_one_of_equal_relevance():
    old = fact("preferred_time", "morning", days_ago=120, fact_id="old")
    new = fact("preferred_time", "afternoon", days_ago=2, fact_id="new", pet_id="P-1")
    ranked = HybridRanker().rank([old, new], "what time do I prefer", NOW)
    assert [s.fact.fact_id for s in ranked] == ["new", "old"]


def test_changing_the_weights_changes_the_order():
    recent_irrelevant = fact("contact_preference", "WhatsApp", days_ago=0, fact_id="recent")
    old_relevant = fact("preferred_groomer", "Asha", days_ago=200, fact_id="old")
    query = "which groomer"
    default = HybridRanker().rank([recent_irrelevant, old_relevant], query, NOW)
    only_recency = HybridRanker(RankingWeights(0.0, 1.0, 0.0)).rank(
        [recent_irrelevant, old_relevant], query, NOW
    )
    assert default[0].fact.fact_id == "old" and only_recency[0].fact.fact_id == "recent"


def test_recency_ranking_ignores_the_question():
    facts = [fact("a", "x", days_ago=30, fact_id="f1"), fact("b", "y", days_ago=1, fact_id="f2")]
    for query in ("groomer", "something else"):
        assert [s.fact.fact_id for s in RecencyRanker().rank(facts, query, NOW)] == ["f2", "f1"]


def test_embedding_ranking_finds_a_related_fact_without_shared_topic_words():
    embedder = HashingEmbedder()
    same = embedder.embed(["preferred time morning", "preferred time morning"])
    assert cosine(same[0], same[1]) == pytest.approx(1.0)
    assert embedder.embed(["morning"])[0] == embedder.embed(["morning"])[0]  # deterministic
    assert embedder.embed(["the a of"])[0] == [0.0] * embedder.dim  # only stop words: zero vector
    facts = [
        fact("contact_preference", "WhatsApp messages", fact_id="c"),
        fact("preferred_time", "mornings", fact_id="t"),
    ]
    ranked = EmbeddingRanker(embedder).rank(facts, "I like the morning", NOW)
    assert ranked[0].fact.fact_id == "t" and ranked[0].score > ranked[1].score
    assert EmbeddingRanker(embedder).rank([], "x", NOW) == []


def test_embedding_ranker_uses_stored_vectors_when_given():
    embedder = HashingEmbedder()
    facts = [fact("a", "alpha", fact_id="f1"), fact("b", "beta", fact_id="f2")]
    wrong = {
        "f1": embedder.embed(["beta"])[0],
        "f2": embedder.embed(["alpha"])[0],
    }  # swapped on purpose
    ranked = EmbeddingRanker(embedder).rank(facts, "alpha", NOW, wrong)
    assert ranked[0].fact.fact_id == "f2"


def test_make_ranker_and_the_missing_optional_embedder(monkeypatch):
    assert isinstance(make_ranker("hybrid"), HybridRanker)
    assert isinstance(make_ranker("recency"), RecencyRanker)
    assert isinstance(make_ranker("embedding"), EmbeddingRanker)
    with pytest.raises(ValueError, match="memory.ranking"):
        make_ranker("magic")
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import fails
    with pytest.raises(EmbedderUnavailable, match="sentence-transformers"):
        SentenceTransformerEmbedder()
