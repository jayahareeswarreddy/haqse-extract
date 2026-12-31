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
    assert all(sum(v is not None for v in r["label"].values()) >= 2 for r in ROWS)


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
