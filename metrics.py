"""Scoring for HaqSe-Extract. Pure Python, no model or GPU needed.

Besides plain accuracy it reports the number that matters for this task:
the hallucination rate, i.e. how often the model fills in a field whose value
the text never states. A model that guesses can score well on accuracy and
still tell someone they qualify for a scheme they do not.

Predictions are parsed leniently so a base model is not failed on formatting
alone: the first JSON object in the reply is used, missing keys count as null,
extra keys are ignored, and obvious spelling variants are normalised ("67" ->
67, "telangana" -> "Telangana", "Yes" -> true). A reply with no JSON object at
all scores as wrong on every field. The strict rate (the reply is exactly the
schema) is reported separately.
"""

import json
import re
from collections import defaultdict

from schema import ENUMS, FIELDS, STATES, parse_output

INT_FIELDS = {"age", "annual_income_inr", "disability_percent"}
STATE_LOOKUP = {name.lower(): name for name in STATES}
NULL_WORDS = {"", "null", "none", "unknown", "n/a", "na", "not stated", "not specified", "not mentioned"}


def _norm(field, value):
    if isinstance(value, str):
        v = value.strip()
        if v.lower() in NULL_WORDS:
            return None
        if field in INT_FIELDS:
            try:
                return int(float(v.replace(",", "")))
            except ValueError:
                return v
        if field == "bpl_card":
            return {"true": True, "yes": True, "false": False, "no": False}.get(v.lower(), v)
        if field == "state":
            return STATE_LOOKUP.get(v.lower(), v)
        return v.lower().replace(" ", "_")
    if isinstance(value, float) and value == int(value):
        return int(value)
    return value


def lenient_parse(text):
    """Return {field: value} for the first JSON object in `text`, or None."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    return {f: _norm(f, obj.get(f)) for f in FIELDS}


def same(a, b):
    return a == b and type(a) is type(b)


def score(rows):
    """rows: dicts with `gold` (label), `output` (raw model text), `lang`, `probe`.

    Returns an overall summary plus breakdowns per field, language and probe.
    """
    per_field = {f: defaultdict(int) for f in FIELDS}
    groups = defaultdict(lambda: defaultdict(int))
    total = defaultdict(int)

    for row in rows:
        gold, pred = row["gold"], lenient_parse(row["output"])
        keys = [("all", "all"), ("lang", row.get("lang")), ("probe", row.get("probe"))]
        total["n"] += 1
        total["strict_valid"] += parse_output(row["output"]) is not None
        total["parseable"] += pred is not None
        all_right = pred is not None
        for f in FIELDS:
            g, p = gold[f], (pred or {}).get(f)
            c = per_field[f]
            right = pred is not None and same(g, p)
            all_right = all_right and right
            if g is None:
                c["gold_null"] += 1
                c["invented"] += p is not None
            else:
                c["gold_set"] += 1
                c["recalled"] += right
                c["wrong_value"] += (p is not None) and not right
            c["correct"] += right
            c["total"] += 1
            for kind, name in keys:
                if name is None:
                    continue
                grp = groups[(kind, name)]
                grp["cells"] += 1
                grp["cells_right"] += right
                if g is None:
                    grp["null_cells"] += 1
                    grp["invented"] += p is not None
        total["exact"] += all_right
        for kind, name in keys:
            if name is not None:
                groups[(kind, name)]["n"] += 1
                groups[(kind, name)]["exact"] += all_right

    def rate(a, b):
        return round(a / b, 4) if b else None

    n = total["n"]
    sums = lambda key: sum(per_field[f][key] for f in FIELDS)
    summary = {
        "n": n,
        "strict_valid_rate": rate(total["strict_valid"], n),
        "parseable_rate": rate(total["parseable"], n),
        "exact_match": rate(total["exact"], n),
        "field_accuracy": rate(sums("correct"), sums("total")),
        "recall_of_stated": rate(sums("recalled"), sums("gold_set")),
        "wrong_value_rate": rate(sums("wrong_value"), sums("gold_set")),
        "hallucination_rate": rate(sums("invented"), sums("gold_null")),
    }
    fields = {
        f: {
            "accuracy": rate(c["correct"], c["total"]),
            "recall": rate(c["recalled"], c["gold_set"]),
            "hallucination": rate(c["invented"], c["gold_null"]),
        }
        for f, c in per_field.items()
    }
    breakdown = {
        f"{kind}:{name}": {
            "n": g["n"],
            "exact_match": rate(g["exact"], g["n"]),
            "field_accuracy": rate(g["cells_right"], g["cells"]),
            "hallucination_rate": rate(g["invented"], g["null_cells"]),
        }
        for (kind, name), g in sorted(groups.items()) if kind != "all"
    }
    return {"summary": summary, "fields": fields, "breakdown": breakdown}


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def report(name, result):
    s = result["summary"]
    lines = [
        f"### {name}  (n={s['n']})",
        "",
        "| metric | value |",
        "|---|---|",
        f"| exact match (all 10 fields right) | {pct(s['exact_match'])} |",
        f"| field accuracy | {pct(s['field_accuracy'])} |",
        f"| stated facts recovered | {pct(s['recall_of_stated'])} |",
        f"| wrong value given | {pct(s['wrong_value_rate'])} |",
        f"| **invented a value that was not stated** | **{pct(s['hallucination_rate'])}** |",
        f"| reply is exactly the schema | {pct(s['strict_valid_rate'])} |",
        f"| reply contains parseable JSON | {pct(s['parseable_rate'])} |",
    ]
    return "\n".join(lines)
