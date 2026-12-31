"""The output schema for HaqSe-Extract.

A person describes their situation in plain English or Hindi. The model returns
one JSON object with exactly these keys. A field is null when the text does not
say; it is never guessed. That rule is the point of the project: telling
someone they qualify for a scheme because the model invented a fact is the
failure that matters most.
"""

import json
import re

FIELDS = [
    "age",
    "gender",
    "state",
    "area",
    "marital_status",
    "annual_income_inr",
    "category",
    "disability_percent",
    "bpl_card",
    "occupation",
]

ENUMS = {
    "gender": ["male", "female"],
    "area": ["rural", "urban"],
    "marital_status": ["married", "unmarried", "widowed", "divorced"],
    "category": ["general", "obc", "sc", "st"],
    "occupation": [
        "farmer",
        "daily_wage_worker",
        "self_employed",
        "salaried",
        "unemployed",
        "student",
        "homemaker",
        "retired",
    ],
}

# Canonical English name -> Hindi name, as people write it.
STATES = {
    "Andhra Pradesh": "आंध्र प्रदेश",
    "Assam": "असम",
    "Bihar": "बिहार",
    "Chhattisgarh": "छत्तीसगढ़",
    "Delhi": "दिल्ली",
    "Gujarat": "गुजरात",
    "Haryana": "हरियाणा",
    "Jharkhand": "झारखंड",
    "Karnataka": "कर्नाटक",
    "Kerala": "केरल",
    "Madhya Pradesh": "मध्य प्रदेश",
    "Maharashtra": "महाराष्ट्र",
    "Odisha": "ओडिशा",
    "Punjab": "पंजाब",
    "Rajasthan": "राजस्थान",
    "Tamil Nadu": "तमिल नाडु",
    "Telangana": "तेलंगाना",
    "Uttar Pradesh": "उत्तर प्रदेश",
    "Uttarakhand": "उत्तराखंड",
    "West Bengal": "पश्चिम बंगाल",
}

SYSTEM_PROMPT = (
    "Extract the facts the person states about themselves as one JSON object with "
    "exactly these keys: " + ", ".join(FIELDS) + ". "
    "Use null for anything not stated. Never guess. "
    "annual_income_inr is the household income per year in rupees. "
    "disability_percent is 0 when the person says they have no disability. "
    "Ignore facts about other people. Reply with the JSON object only."
)


DETAILED_PROMPT = SYSTEM_PROMPT + (
    "\n\nAllowed values (use these exact strings):\n"
    + "\n".join(f"- {k}: {', '.join(v)}" for k, v in ENUMS.items())
    + "\n- state: one of " + ", ".join(STATES)
    + "\n- age, annual_income_inr, disability_percent: integers"
    + "\n- bpl_card: true or false"
    + "\nA monthly income must be multiplied by 12. 'Single' means unmarried."
    + '\n\nExample: "I am a 67 year old widow in a village in Telangana. My son sends me 3000 rupees a month." ->\n'
    + '{"age": 67, "gender": "female", "state": "Telangana", "area": "rural", "marital_status": "widowed", '
    + '"annual_income_inr": 36000, "category": null, "disability_percent": null, "bpl_card": null, "occupation": null}'
)


def empty():
    return {f: None for f in FIELDS}


def validate(d):
    """Return a list of problems with a label or prediction (empty list = valid)."""
    if not isinstance(d, dict):
        return ["not an object"]
    errors = []
    if list(d.keys()) != FIELDS:
        errors.append(f"keys must be exactly {FIELDS} in that order")
        return errors
    for field, value in d.items():
        if value is None:
            continue
        if field in ENUMS:
            if value not in ENUMS[field]:
                errors.append(f"{field}: {value!r} not in {ENUMS[field]}")
        elif field == "state":
            if value not in STATES:
                errors.append(f"state: {value!r} not a known state")
        elif field == "bpl_card":
            if not isinstance(value, bool):
                errors.append("bpl_card must be true/false")
        else:  # integers
            if isinstance(value, bool) or not isinstance(value, int):
                errors.append(f"{field} must be an integer")
                continue
            lo, hi = {"age": (0, 120), "annual_income_inr": (0, 10**8), "disability_percent": (0, 100)}[field]
            if not lo <= value <= hi:
                errors.append(f"{field}: {value} outside {lo}..{hi}")
    return errors


def to_json(label):
    """Canonical text form of a label: fixed key order, Unicode kept."""
    return json.dumps({f: label.get(f) for f in FIELDS}, ensure_ascii=False)


def parse_output(text):
    """Parse a model reply into a label dict, or None if it is not a valid one."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.IGNORECASE | re.MULTILINE).strip()
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if isinstance(obj, dict) and set(obj) == set(FIELDS):
        obj = {f: obj[f] for f in FIELDS}
    return obj if not validate(obj) else None


def build_messages(text, detailed=False):
    """The chat the model sees. Training uses the short prompt; the strongest
    baseline gets the detailed one (allowed values and a worked example)."""
    return [
        {"role": "system", "content": DETAILED_PROMPT if detailed else SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
