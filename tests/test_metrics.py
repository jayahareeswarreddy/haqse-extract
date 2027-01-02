import json

import pytest

from metrics import lenient_parse, score
from schema import empty, to_json


def label(**kw):
    d = empty()
    d.update(kw)
    return d


def rows(pairs):
    return [{"gold": g, "output": o, "lang": "en", "probe": "format"} for g, o in pairs]


GOLD = label(age=67, state="Telangana", disability_percent=0)


def test_perfect_answers_score_perfectly():
    s = score(rows([(GOLD, to_json(GOLD))]))["summary"]
    assert s["exact_match"] == 1.0 and s["field_accuracy"] == 1.0
    assert s["hallucination_rate"] == 0.0 and s["strict_valid_rate"] == 1.0


def test_always_null_never_hallucinates_but_recalls_nothing():
    s = score(rows([(GOLD, to_json(empty()))]))["summary"]
    assert s["hallucination_rate"] == 0.0 and s["recall_of_stated"] == 0.0
    assert s["exact_match"] == 0.0


def test_filling_an_unstated_field_is_a_hallucination():
    guess = label(age=67, state="Telangana", disability_percent=0, occupation="farmer")
    s = score(rows([(GOLD, to_json(guess))]))["summary"]
    assert s["hallucination_rate"] == pytest.approx(1 / 7, abs=1e-3)  # 1 of the 7 unstated fields
    assert s["exact_match"] == 0.0 and s["recall_of_stated"] == 1.0


def test_wrong_value_is_counted_separately_from_hallucination():
    wrong = label(age=68, state="Telangana", disability_percent=0)
    s = score(rows([(GOLD, to_json(wrong))]))["summary"]
    assert s["wrong_value_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert s["hallucination_rate"] == 0.0


def test_no_json_scores_wrong_on_every_field():
    s = score(rows([(GOLD, "Sorry, I cannot help")]))["summary"]
    assert s["field_accuracy"] == 0.0 and s["parseable_rate"] == 0.0


def test_zero_is_not_null():
    # Saying "no disability" (0) when the text states none is right; null would miss it.
    s = score(rows([(GOLD, to_json(label(age=67, state="Telangana")))]))["summary"]
    assert s["recall_of_stated"] == pytest.approx(2 / 3, abs=1e-3)


def test_lenient_parse_normalises_common_variants():
    parsed = lenient_parse('Sure: {"age": "67", "state": "telangana", "bpl_card": "Yes", "gender": "Female", "extra": 1}')
    assert parsed["age"] == 67 and parsed["state"] == "Telangana"
    assert parsed["bpl_card"] is True and parsed["gender"] == "female"
    assert parsed["occupation"] is None and "extra" not in parsed


def test_strict_rate_penalises_extra_text_but_lenient_still_scores():
    s = score(rows([(GOLD, "Here you go: " + to_json(GOLD))]))["summary"]
    assert s["strict_valid_rate"] == 0.0 and s["exact_match"] == 1.0


def test_bool_is_not_confused_with_int():
    gold = label(bpl_card=True)
    s = score(rows([(gold, json.dumps({**empty(), "bpl_card": 1}))]))["summary"]
    assert s["recall_of_stated"] == 0.0


def test_compact_reply_scores_the_same_as_the_full_reply():
    from schema import to_compact_json
    gold = label(age=67, state="Telangana")
    full = score(rows([(gold, to_json(gold))]))["summary"]
    compact = score(rows([(gold, to_compact_json(gold))]))["summary"]
    assert full == compact
    assert compact["exact_match"] == 1.0 and compact["strict_valid_rate"] == 1.0


def test_empty_object_is_the_right_answer_for_a_message_with_no_facts():
    s = score(rows([(empty(), "{}")]))["summary"]
    assert s["exact_match"] == 1.0 and s["hallucination_rate"] == 0.0
