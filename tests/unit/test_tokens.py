import pytest

from servicemate.llm.client import Message
from servicemate.llm.tokens import HeuristicCounter, HFTokenizerCounter, TokenCounter, make_counter


def test_heuristic_counts_text_and_handles_empty_text():
    counter = HeuristicCounter(chars_per_token=4.0)
    assert counter.count("") == 0
    assert counter.count("abcd") == 1
    assert counter.count("abcde") == 2
    assert counter.count("x" * 400) == 100


def test_message_counting_adds_overhead_per_message_and_a_reply_primer():
    counter = HeuristicCounter(chars_per_token=4.0, per_message=4, reply_primer=3)
    messages = [Message("system", "x" * 40), Message("user", "y" * 8)]
    assert counter.count(messages) == (10 + 4) + (2 + 4) + 3


def test_counters_satisfy_the_protocol():
    assert isinstance(HeuristicCounter(), TokenCounter)


def test_make_counter_defaults_to_the_heuristic_counter():
    assert isinstance(make_counter(), HeuristicCounter)
    assert isinstance(make_counter("heuristic"), HeuristicCounter)


def test_make_counter_rejects_unknown_specs():
    with pytest.raises(ValueError):
        make_counter("bogus:thing")


def test_make_counter_falls_back_with_a_warning_when_the_optional_package_is_missing():
    pytest.importorskip("pytest")  # keeps the intent explicit: only transformers is missing
    try:
        import transformers  # noqa: F401
    except ImportError:
        with pytest.warns(UserWarning, match="heuristic counter"):
            counter = make_counter("hf:some/model")
        assert isinstance(counter, HeuristicCounter)


def test_hf_counter_uses_the_injected_tokenizer():
    class StubTokenizer:
        def encode(self, text, add_special_tokens=False):
            return text.split()

    counter = HFTokenizerCounter(tokenizer=StubTokenizer())
    assert counter.count("one two three") == 3
    assert counter.count([Message("user", "one two")]) == 2 + 4 + 3


def test_tiktoken_counter_if_installed_and_vocabulary_reachable():
    pytest.importorskip("tiktoken")
    counter = make_counter("tiktoken:cl100k_base")
    if isinstance(counter, HeuristicCounter):
        pytest.skip("tiktoken vocabulary could not be downloaded")
    assert counter.count("Hello world") == 2
