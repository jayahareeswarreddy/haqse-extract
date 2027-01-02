import json

from schema import FIELDS, empty, parse_output, to_json, validate


def test_empty_label_is_valid_and_all_null():
    label = empty()
    assert validate(label) == []
    assert all(v is None for v in label.values())


def test_validate_rejects_bad_values():
    bad = empty()
    bad.update(age=200, state="Atlantis", gender="robot", bpl_card="yes", annual_income_inr=1.5)
    problems = " ".join(validate(bad))
    for field in ("age", "state", "gender", "bpl_card", "annual_income_inr"):
        assert field in problems


def test_validate_rejects_wrong_keys():
    assert validate({"age": 5})


def test_zero_disability_is_valid_and_distinct_from_null():
    label = empty()
    label["disability_percent"] = 0
    assert validate(label) == []
    assert label["disability_percent"] is not None


def test_to_json_has_fixed_key_order_and_keeps_unicode():
    label = empty()
    label["age"] = 5
    assert list(json.loads(to_json(label))) == FIELDS


def test_parse_output_accepts_fenced_json():
    reply = "```json\n" + to_json(empty()) + "\n```"
    assert parse_output(reply) == empty()


def test_parse_output_rejects_prose_and_invalid_values():
    assert parse_output("I think the person is 67") is None
    bad = json.loads(to_json(empty()))
    bad["age"] = "sixty"
    assert parse_output(json.dumps(bad)) is None


def test_compact_json_keeps_only_stated_fields_in_order():
    from schema import to_compact_json
    label = empty()
    label.update(state="Goa", age=64, disability_percent=0)
    assert to_compact_json(label) == '{"age": 64, "state": "Goa", "disability_percent": 0}'
    assert to_compact_json(empty()) == "{}"


def test_parse_output_accepts_compact_and_full_replies_and_treats_missing_as_null():
    from schema import to_compact_json
    label = empty()
    label.update(age=64, state="Goa")
    assert parse_output(to_compact_json(label)) == label
    assert parse_output(to_json(label)) == label
    assert parse_output("{}") == empty()


def test_parse_output_rejects_unknown_keys_and_bad_values_in_compact_form():
    assert parse_output('{"nickname": "x"}') is None
    assert parse_output('{"state": "Atlantis"}') is None
    assert parse_output('{"age": "sixty"}') is None


def test_both_prompt_versions_are_available_and_differ():
    from schema import PROMPT_V2, SYSTEM_PROMPT, build_messages
    assert build_messages("hi", version=2)[0]["content"] == PROMPT_V2
    assert build_messages("hi")[0]["content"] == SYSTEM_PROMPT
    assert "leave out" in SYSTEM_PROMPT and "exactly these keys" in PROMPT_V2
    assert build_messages("hi", detailed=True)[0]["content"].startswith(SYSTEM_PROMPT)
