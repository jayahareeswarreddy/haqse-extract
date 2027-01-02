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
    # added in v3 (v1 and v2 knew only the twenty above)
    "Arunachal Pradesh": "अरुणाचल प्रदेश",
    "Goa": "गोवा",
    "Himachal Pradesh": "हिमाचल प्रदेश",
    "Manipur": "मणिपुर",
    "Meghalaya": "मेघालय",
    "Mizoram": "मिज़ोरम",
    "Nagaland": "नागालैंड",
    "Sikkim": "सिक्किम",
    "Tripura": "त्रिपुरा",
    "Jammu and Kashmir": "जम्मू और कश्मीर",
    "Ladakh": "लद्दाख",
    "Puducherry": "पुदुचेरी",
    "Chandigarh": "चंडीगढ़",
    "Andaman and Nicobar Islands": "अंडमान और निकोबार द्वीप समूह",
    "Lakshadweep": "लक्षद्वीप",
    "Dadra and Nagar Haveli and Daman and Diu": "दादरा और नगर हवेली और दमन और दीव",
}

# The prompt v1 and v2 were trained with (full output: every key, null when not stated).
PROMPT_V2 = (
    "Extract the facts the person states about themselves as one JSON object with "
    "exactly these keys: " + ", ".join(FIELDS) + ". "
    "Use null for anything not stated. Never guess. "
    "annual_income_inr is the household income per year in rupees. "
    "disability_percent is 0 when the person says they have no disability. "
    "Ignore facts about other people. Reply with the JSON object only."
)

# v3: compact output. Only the facts the text states are written, so the reply is about a quarter as long.
SYSTEM_PROMPT = (
    "Extract the facts the person states about themselves as one JSON object. "
    "Use only these keys: " + ", ".join(FIELDS) + ". "
    "Include a key only if the text states it; leave out everything else, and never guess. "
    "annual_income_inr is the household income per year in rupees. "
    "disability_percent is 0 when the person says they have no disability. "
    "Ignore facts about other people. Reply with the JSON object only, or {} if nothing is stated."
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
    + '"annual_income_inr": 36000}'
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


def to_compact_json(label):
    """The v3 target text: only the stated fields, in the fixed key order. {} when nothing is stated."""
    return json.dumps({f: label[f] for f in FIELDS if label.get(f) is not None}, ensure_ascii=False)


def parse_output(text):
    """Parse a model reply (compact or full) into a label dict, or None if it is not a valid one.
    Missing keys count as not stated."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.IGNORECASE | re.MULTILINE).strip()
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if isinstance(obj, dict) and set(obj) <= set(FIELDS):
        obj = {f: obj.get(f) for f in FIELDS}
    return obj if not validate(obj) else None


def build_messages(text, detailed=False, version=3):
    """The chat the model sees. Training uses the short prompt of its own version; the strongest
    baseline gets the detailed one (allowed values and a worked example). version=2 reproduces
    the prompt v1 and v2 were trained with."""
    system = PROMPT_V2 if version == 2 else (DETAILED_PROMPT if detailed else SYSTEM_PROMPT)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": text},
    ]
