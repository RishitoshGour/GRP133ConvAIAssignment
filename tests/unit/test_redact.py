from servicemate.observability.redact import PATTERNS, Redactor, scan_text


def test_patterns_replace_e_mails_phones_cards_addresses_pin_codes_and_customer_ids():
    redactor = Redactor()
    cases = {
        "mail me at anita.rao@example.test please": "mail me at [EMAIL] please",
        "call +91 00000 12345 today": "call [PHONE] today",
        "my number is 9876543210": "my number is [PHONE]",
        "or 98765-43210": "or [PHONE]",
        "card 4111 1111 1111 1111 expires soon": "card [CARD] expires soon",
        "card 4111-1111-1111-1111": "card [CARD]",
        "I live at 12 Green Park Road near the mall": "I live at [ADDRESS] near the mall",
        "pin code 560001": "[PIN]",
        "PIN: 400001": "[PIN]",
        "what does C-101 prefer?": "what does [CUSTOMER_ID] prefer?",
    }
    for text, expected in cases.items():
        assert redactor.text(text) == expected, text


def test_ids_dates_prices_and_times_are_not_personal_and_stay():
    redactor = Redactor()
    for text in (
        "slot S-20261212-0900-A on 2026-12-12 at 09:00",
        "booking B-0001 for pet P-1 costs INR 1500",
        "book 12 December, 15 minutes, 3 steps",
        "20261212-0900",
        "prompt 2417 tokens and reply 400",
    ):
        assert redactor.text(text) == text, text


def test_names_of_owners_and_pets_are_replaced_case_insensitively():
    redactor = Redactor(owners=["Anita Rao"], pets=["Bruno", "Luna"])
    assert redactor.text("Anita Rao booked for Bruno") == "[NAME] booked for [PET]"  # one name
    assert redactor.text("anita wants luna's bath") == "[NAME] wants [PET]'s bath"
    assert redactor.text("Mrs Rao says BRUNO is calm") == "Mrs [NAME] says [PET] is calm"
    assert redactor.text("the brunosaurus") == "the brunosaurus"  # whole words only
    assert Redactor().text("Bruno") == "Bruno"  # no names known, none removed


def test_a_name_glued_to_other_words_by_an_underscore_is_still_a_name():
    redactor = Redactor(owners=["Anita Rao"], pets=["Bruno"])
    assert redactor.text("bruno_has_sensitive_skin") == "[PET]_has_sensitive_skin"
    assert redactor.text("skin_of_bruno") == "skin_of_[PET]"
    assert redactor.text("anita_rao_prefers_mornings") == "[NAME]_[NAME]_prefers_mornings"
    assert redactor.scan("bruno_has_sensitive_skin") == ["pet_name"]
    assert redactor.text("preferred_time_and_groomer") == "preferred_time_and_groomer"
    assert (
        redactor.text("brunos_toys and unbruno") == "brunos_toys and unbruno"
    )  # letters on a side


def test_the_default_redactor_knows_the_synthetic_data_of_the_centre():
    redactor = Redactor.default(extra_owners=["Zed Quark"], extra_pets=["Fluffy"])
    assert redactor.text("Vikram Shah and Max, Coco, Milo, Fluffy, Zed") == (
        "[NAME] and [PET], [PET], [PET], [PET], [NAME]"
    )
    assert "Anita" in redactor.owners and "Bruno" in redactor.pets


def test_value_redacts_every_string_in_nested_data_and_keeps_the_rest():
    redactor = Redactor(pets=["Bruno"])
    data = {
        "pet": "Bruno",
        "list": ["mail a@b.test", 3, None, True, {"deep": "call 9876543210"}],
        "n": 4.5,
    }
    assert redactor.value(data) == {
        "pet": "[PET]",
        "list": ["mail [EMAIL]", 3, None, True, {"deep": "call [PHONE]"}],
        "n": 4.5,
    }
    assert data["pet"] == "Bruno"  # the input is not changed


def test_scan_reports_what_is_still_in_a_text():
    redactor = Redactor(owners=["Anita Rao"], pets=["Bruno"])
    assert redactor.scan("nothing personal here, slot S-20261212-0900-A") == []
    found = redactor.scan("Anita Rao, Bruno, a@b.test, 9876543210, C-101")
    assert {"owner_name", "pet_name", "email", "phone", "customer_id"} <= set(found)
    assert scan_text("write to a@b.test") == ["email"]


def test_redacted_text_scans_clean_for_every_pattern():
    redactor = Redactor(owners=["Anita Rao"], pets=["Bruno"])
    text = (
        "Anita Rao a@b.test +91 00000 12345 4111 1111 1111 1111 12 Green Park Road pin code 560001 "
        "C-101 Bruno"
    )
    assert redactor.scan(redactor.text(text)) == []
    assert len(PATTERNS) == 6
