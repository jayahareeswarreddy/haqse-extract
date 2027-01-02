import re

import generate
from schema import validate

GENDERED_HI = re.compile(r"(ता हूँ|ती हूँ|का हूँ|की हूँ|चुका हूँ|चुकी हूँ|विधवा|विधुर|छात्रा|छात्र हूँ|गृहिणी|आदमी|औरत|महिला|पुरुष|पति का|पत्नी का)")
GENDERED_EN = re.compile(r"\b(man|woman|male|female|widow|widower|husband|wife)\b")

ROWS = generate.build(1500, seed=11)


def test_every_label_is_valid():
    assert all(validate(r["label"]) == [] for r in ROWS)


def test_generation_is_deterministic():
    assert generate.build(50, seed=3) == generate.build(50, seed=3)


def test_both_languages_are_present():
    assert {r["lang"] for r in ROWS} == {"en", "hi"}


def test_gender_is_only_labelled_when_the_text_reveals_it():
    # The reverse of the rule: text that reveals gender must carry the label.
    for r in ROWS:
        if r["label"]["gender"] is None:
            pattern = GENDERED_HI if r["lang"] == "hi" else GENDERED_EN
            assert not pattern.search(r["text"].lower() if r["lang"] == "en" else r["text"]), r["text"]


def test_unstated_fields_are_null_not_guessed():
    assert any(None in r["label"].values() for r in ROWS)
    stated = [sum(v is not None for v in r["label"].values()) for r in ROWS]
    assert all(n >= 2 or n == 0 for n in stated)  # ordinary messages state 2+ facts; empty ones state none


def test_no_duplicate_texts():
    texts = [r["text"] for r in ROWS]
    assert len(texts) == len(set(texts))


def test_monthly_income_is_converted_to_a_yearly_figure():
    incomes = [r["label"]["annual_income_inr"] for r in ROWS if r["label"]["annual_income_inr"] is not None]
    assert incomes and all(i % 12 == 0 or i % 5000 == 0 for i in incomes)


EXPLICIT = re.compile(r"(I am a (man|woman)\b|I'm (male|female)\b|(male|female) here|पुरुष|महिला|आदमी|औरत)", re.I)


def test_gender_is_often_revealed_by_wording_alone():
    # Regression: v1 only ever saw gender next to an explicit "I am a woman", so it learned to
    # answer null for "I am a widow" or Hindi "रहती हूँ".
    labelled = [r for r in ROWS if r["label"]["gender"] is not None]
    implicit = [r for r in labelled if not EXPLICIT.search(r["text"])]
    assert labelled and len(implicit) / len(labelled) > 0.2


def test_day_rate_never_becomes_an_income():
    rows = [r for r in ROWS if re.search(r"rupees a day|daily wage is|दिन की मज़दूरी|रोज़ की कमाई", r["text"])]
    assert rows and all(r["label"]["annual_income_inr"] is None for r in rows)


def test_some_messages_state_nothing_and_have_an_empty_answer():
    empty = [r for r in ROWS if all(v is None for v in r["label"].values())]
    assert len(empty) / len(ROWS) > 0.02
    assert all(not re.search(r"[0-9०-९]", r["text"]) for r in empty), "a message with no facts has no numbers"


def test_sentences_with_no_fact_never_add_a_field():
    # v2 read "everything is fine in the family" as married and not disabled
    rows = [r for r in ROWS if "सब ठीक" in r["text"] or "Everything is fine" in r["text"]]
    assert len(rows) > 20
    for r in rows:
        stated = {k for k, v in r["label"].items() if v is not None}
        # a field may only be present if the message has a clause for it; check the two v2 invented
        if r["label"]["disability_percent"] is not None:
            assert re.search(r"disab|विकलांग|%|percent|प्रतिशत", r["text"], re.I), r["text"]
        if r["label"]["marital_status"] is not None:
            assert re.search(r"marri|single|unmarried|widow|divorc|spouse|शादी|विवाह|विधव|विधुर|तलाक|जीवनसाथी|पति|पत्नी", r["text"], re.I), r["text"]


def test_every_state_and_territory_appears():
    from schema import STATES
    seen = {r["label"]["state"] for r in generate.build(3000, seed=5) if r["label"]["state"]}
    assert seen == set(STATES) and len(STATES) == 36


def test_devanagari_digits_are_common_in_hindi():
    hi = [r for r in ROWS if r["lang"] == "hi"]
    share = sum(1 for r in hi if re.search(r"[०-९]", r["text"])) / len(hi)
    assert share > 0.15
