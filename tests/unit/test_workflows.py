from servicemate.core import workflows as wf
from servicemate.memory.store import Fact, ForgetReport, Selector
from servicemate.observability.logger import ListLogger
from servicemate.tools.registry import ErrorCode


def fact(number, key, value, pet_id=None):
    return Fact(f"f{number}", "C-101", "semantic", key, value, pet_id=pet_id)


FACTS = [
    fact(1, "preferred_groomer", "Asha"),
    fact(2, "preferred_time", "afternoon"),
    fact(3, "coat_note", "sensitive skin", pet_id="P-1"),
]


# -- prices and hours ----------------------------------------------------------
def test_an_hours_question_lists_the_hours_and_no_prices(registry, ctx):
    log = ListLogger()
    result = wf.hours_or_price(registry, ctx, "What are your opening hours?", log)
    assert "Mon-Sat 09:00-17:00" in result.reply and "Our prices" not in result.reply
    assert [r.tool for r in result.trace] == ["lookup_services"]
    assert result.trace[0].source == "workflow"
    event = log.of_type("tool_call")[0]
    assert event["tool_name"] == "lookup_services" and event["source"] == "workflow"


def test_a_price_question_is_filtered_by_size_and_leaves_out_the_hours(registry, ctx):
    result = wf.hours_or_price(
        registry, ctx, "How much is a full groom for a large dog?", ListLogger()
    )
    assert registry.calls[0][1] == {"size": "large", "species": "dog"}
    assert "Full groom" in result.reply and "INR 1500" in result.reply
    assert "INR 900" in result.reply and "Mon-Sat" not in result.reply


def test_a_price_question_without_a_size_shows_every_size(registry, ctx):
    result = wf.hours_or_price(registry, ctx, "What are your prices?", ListLogger())
    assert "small INR 500, medium INR 700, large INR 900" in result.reply


def test_hours_and_prices_in_one_message_get_both(registry, ctx):
    result = wf.hours_or_price(registry, ctx, "What are your hours and prices?", ListLogger())
    assert "Mon-Sat" in result.reply and "Our prices" in result.reply


def test_a_failing_lookup_gives_an_honest_reply(registry, ctx):
    registry.fail_next("lookup_services", ErrorCode.TIMEOUT)
    result = wf.hours_or_price(registry, ctx, "hours?", ListLogger())
    assert result.stop_reason == "tool_error" and "cannot confirm" in result.reply


# -- own bookings and pets -----------------------------------------------------
def test_upcoming_bookings_are_listed_for_this_customer_only(registry, ctx, backend):
    backend.add_booking("C-101", "P-1", "full_groom", "S-20261212-0900-A")
    backend.add_booking("C-102", "P-3", "bath", "S-20261212-1000-A")
    reply = wf.list_bookings_reply(registry, ctx, ListLogger()).reply
    assert "Bruno's full groom on 2026-12-12 at 09:00" in reply and "Max" not in reply


def test_no_bookings_and_no_pets_have_their_own_texts(registry, ctx, backend):
    assert (
        wf.list_bookings_reply(registry, ctx, ListLogger()).reply
        == "You have no upcoming bookings."
    )
    backend.pets.clear()
    assert "no pets" in wf.list_pets_reply(registry, ctx, ListLogger()).reply


def test_pets_are_listed_for_this_customer_only(registry, ctx):
    reply = wf.list_pets_reply(registry, ctx, ListLogger()).reply
    assert "Bruno (dog, beagle, medium)" in reply and "Luna" in reply and "Max" not in reply


# -- memory --------------------------------------------------------------------
def test_the_memory_answer_is_exactly_the_stored_table():
    reply = wf.memory_read_reply(FACTS)
    assert "Preferred groomer: Asha" in reply and "Coat note (pet P-1): sensitive skin" in reply
    assert wf.memory_read_reply([]) == "I have nothing saved about you yet."


def test_forget_picks_the_one_fact_that_matches_the_words():
    plan = wf.plan_forget("Forget my groomer preference", FACTS)
    assert plan.selector == Selector(fact_ids=("f1",)) and [f.value for f in plan.matched] == [
        "Asha"
    ]
    assert wf.plan_forget("please forget Asha", FACTS).selector.fact_ids == ("f1",)
    assert wf.plan_forget("forget my afternoon preference", FACTS).selector.fact_ids == ("f2",)


def test_forget_asks_when_two_facts_match_equally():
    plan = wf.plan_forget("forget my preferred thing", FACTS)
    assert plan.selector is None
    assert (
        "Which of these" in plan.message and "Asha" in plan.message and "afternoon" in plan.message
    )


def test_forget_says_so_when_nothing_matches_or_nothing_is_saved():
    plan = wf.plan_forget("forget my favourite colour", FACTS)
    assert plan.selector is None and "could not tell which" in plan.message
    assert "nothing to forget" in wf.plan_forget("forget everything", []).message


def test_forget_everything_selects_every_fact():
    for text in ("forget everything", "delete all my data", "erase all that"):
        plan = wf.plan_forget(text, FACTS)
        assert plan.selector == Selector(everything=True) and len(plan.matched) == 3


def test_the_forget_confirmation_names_the_item_and_admits_a_failed_audit():
    plan = wf.plan_forget("forget Asha", FACTS)
    ok = wf.forget_reply(plan, ForgetReport(removed=1))
    assert "forgotten: Preferred groomer: Asha" in ok and "business records" in ok
    bad = wf.forget_reply(plan, ForgetReport(removed=1, audit_ok=False))
    assert "could not verify" in bad


# -- fixed texts ---------------------------------------------------------------
def test_every_refusal_reason_has_a_text_and_unknown_reasons_fall_back():
    for reason in ("vet", "other_customer", "injection", "payment", "off_topic"):
        assert wf.refusal_reply(reason)
    assert wf.refusal_reply("something else") == wf.REFUSALS["off_topic"]
    assert "veterinar" in wf.refusal_reply("vet")
