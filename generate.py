"""Generate synthetic training data: a person's situation in English or Hindi -> JSON.

Every example starts from a complete invented person. Only some of their facts
are written into the text, and the label contains exactly those facts and
nothing else, so "not stated" is learned as null rather than as a guess.

Design rules that keep the labels honest:
  * Gender counts as stated only when the text reveals it (an explicit clause
    or a gendered word such as "widow" or Hindi "रहती"). If gender is not among
    the stated facts, only gender-neutral phrasings are used.
  * "No disability" is a stated fact (0); silence is null.
  * Facts about other people (a son's age, a neighbour's income) are added as
    distractors and must not reach the label.

Run:  python generate.py --n-train 6000 --n-val 300 --seed 7
"""

import argparse
import json
import random
from pathlib import Path

from schema import ENUMS, FIELDS, STATES, empty, to_json, validate

# ---------------------------------------------------------------------------
# Phrasings. Each entry: "any" works for everyone; "m"/"f" reveal gender and are
# only used when gender is one of the stated facts.
# ---------------------------------------------------------------------------

EN = {
    "age": {
        "any": ["I am {age} years old", "I'm {age}", "my age is {age}", "age: {age}",
                "I turned {age} this year", "I am {age} years of age"],
        "m": ["I am a {age} year old man", "I'm a man, {age} years old"],
        "f": ["I am a {age} year old woman", "I'm a woman, {age} years old"],
    },
    "gender": {"m": ["I am a man", "I'm male", "male here"], "f": ["I am a woman", "I'm female", "female here"]},
    "state": {"any": ["I live in {state}", "we are from {state}", "my home is in {state}",
                      "I am a resident of {state}", "we stay in {state}", "from {state}"]},
    "area:rural": {"any": ["I live in a village", "we live in a rural area", "our home is in a rural area",
                           "my village is small and far from town"]},
    "area:urban": {"any": ["I live in the city", "we live in an urban area", "our house is in a city"]},
    "marital:married": {"any": ["I am married", "I'm married with two children", "my spouse and I live together",
                                "my spouse does not work", "I live with my spouse and our kids"]},
    "marital:unmarried": {"any": ["I am unmarried", "I'm single and have never been married", "I have not married"]},
    "marital:widowed": {
        "any": ["my spouse passed away", "I lost my spouse a few years ago"],
        "m": ["I am a widower", "my wife passed away", "my wife died some years ago"],
        "f": ["I am a widow", "my husband passed away", "my husband died a few years back"],
    },
    "marital:divorced": {"any": ["I am divorced", "I got divorced a few years ago"]},
    "income:m": {"any": ["our family earns about {amt} a month", "my monthly income is {amt}",
                         "I earn around {amt} per month", "household income is {amt} monthly",
                         "we make roughly {amt} every month"]},
    "income:y": {"any": ["our yearly family income is {amt}", "annual household income is about {amt}",
                         "we earn {amt} a year", "my income is {amt} per year"]},
    "category:general": {"any": ["we belong to the general category", "our category is General"]},
    "category:obc": {"any": ["we are OBC", "I belong to the OBC category", "our family is in the OBC category"]},
    "category:sc": {"any": ["we belong to a scheduled caste family", "I am from the SC category", "we are SC"]},
    "category:st": {"any": ["we belong to a scheduled tribe", "I am from the ST category", "we are ST"]},
    "disability:pos": {"any": ["I have a {p}% disability", "I am {p}% disabled",
                               "my disability certificate says {p} percent", "I have {p} percent disability"]},
    "disability:zero": {"any": ["I have no disability", "I am not disabled", "I do not have any disability"]},
    "bpl:true": {"any": ["we have a BPL card", "I hold a BPL ration card",
                         "our family is below the poverty line and has a BPL card"]},
    "bpl:false": {"any": ["we do not have a BPL card", "we are not BPL", "I don't have a BPL card"]},
    "occ:farmer": {"any": ["I am a farmer", "I farm a small piece of land", "I work in agriculture on my own land"]},
    "occ:daily_wage_worker": {"any": ["I work as a daily wage labourer", "I do daily wage work at construction sites",
                                      "I am a daily wager"]},
    "occ:self_employed": {"any": ["I run a small shop", "I am self employed", "I have my own small business"]},
    "occ:salaried": {"any": ["I have a salaried job in a private company", "I work as a clerk in an office",
                             "I am a salaried employee"]},
    "occ:unemployed": {"any": ["I am unemployed", "I don't have a job right now", "I am out of work"]},
    "occ:student": {"any": ["I am a student", "I study in college", "I am studying at a university"]},
    "occ:homemaker": {"any": ["I am a homemaker", "I take care of the house and family", "I look after my home full time"]},
    "occ:retired": {"any": ["I am retired", "I retired from my job last year", "I am a retired person"]},
}

HI = {
    "age": {
        "any": ["मेरी उम्र {age} साल है", "उम्र {age} वर्ष है", "मेरी आयु {age} वर्ष है"],
        "m": ["मैं {age} साल का हूँ", "मैं एक {age} साल का आदमी हूँ"],
        "f": ["मैं {age} साल की हूँ", "मैं एक {age} साल की महिला हूँ"],
    },
    "gender": {"m": ["मैं एक पुरुष हूँ", "मैं आदमी हूँ"], "f": ["मैं एक महिला हूँ", "मैं औरत हूँ"]},
    "state": {
        "any": ["हम {state} के रहने वाले हैं", "मेरा घर {state} में है", "हम {state} में रहते हैं"],
        "m": ["मैं {state} में रहता हूँ"],
        "f": ["मैं {state} में रहती हूँ"],
    },
    "area:rural": {
        "any": ["हम गाँव में रहते हैं", "हमारा घर ग्रामीण इलाके में है"],
        "m": ["मैं गाँव में रहता हूँ"],
        "f": ["मैं गाँव में रहती हूँ"],
    },
    "area:urban": {
        "any": ["हम शहर में रहते हैं", "हमारा घर शहरी इलाके में है"],
        "m": ["मैं शहर में रहता हूँ"],
        "f": ["मैं शहर में रहती हूँ"],
    },
    "marital:married": {"any": ["मेरी शादी हो चुकी है", "मैं विवाहित हूँ", "मेरे जीवनसाथी काम नहीं करते",
                                "मेरे जीवनसाथी और बच्चे मेरे साथ रहते हैं"]},
    "marital:unmarried": {"any": ["मेरी शादी नहीं हुई है", "मैं अविवाहित हूँ"]},
    "marital:widowed": {
        "any": ["मेरे जीवनसाथी का देहांत हो चुका है"],
        "m": ["मैं विधुर हूँ", "मेरी पत्नी का देहांत हो गया है"],
        "f": ["मैं विधवा हूँ", "मेरे पति का देहांत हो गया है"],
    },
    "marital:divorced": {"any": ["मेरा तलाक हो चुका है", "मैं तलाकशुदा हूँ"]},
    "income:m": {
        "any": ["हमारे परिवार की महीने की कमाई लगभग {amt} है", "मेरी मासिक आय {amt} है",
                "घर में हर महीने करीब {amt} आते हैं"],
        "m": ["मैं महीने में लगभग {amt} कमाता हूँ"],
        "f": ["मैं महीने में लगभग {amt} कमाती हूँ"],
    },
    "income:y": {"any": ["परिवार की सालाना आमदनी {amt} है", "हमारी सालाना आय करीब {amt} है",
                         "हमारे घर की साल भर की कमाई {amt} है"]},
    "category:general": {"any": ["हम सामान्य वर्ग से हैं", "हमारी श्रेणी सामान्य है"]},
    "category:obc": {"any": ["हम ओबीसी वर्ग से हैं", "हमारा परिवार ओबीसी श्रेणी में आता है"]},
    "category:sc": {"any": ["हम अनुसूचित जाति से हैं", "हमारा परिवार एससी श्रेणी में आता है"]},
    "category:st": {"any": ["हम अनुसूचित जनजाति से हैं", "हमारा परिवार एसटी वर्ग का है"]},
    "disability:pos": {"any": ["मुझे {p} प्रतिशत विकलांगता है", "मेरी विकलांगता {p}% है",
                               "मेरे विकलांगता प्रमाणपत्र में {p} प्रतिशत लिखा है"]},
    "disability:zero": {"any": ["मुझे कोई विकलांगता नहीं है", "मैं विकलांग नहीं हूँ"]},
    "bpl:true": {"any": ["हमारे पास बीपीएल कार्ड है", "हमारा परिवार बीपीएल श्रेणी में है"]},
    "bpl:false": {"any": ["हमारे पास बीपीएल कार्ड नहीं है", "हम बीपीएल में नहीं आते"]},
    "occ:farmer": {
        "any": ["मैं किसान हूँ", "मेरा काम खेती का है"],
        "m": ["मैं खेती करता हूँ"],
        "f": ["मैं खेती करती हूँ"],
    },
    "occ:daily_wage_worker": {
        "any": ["मेरा काम दिहाड़ी मज़दूरी का है", "मैं दिहाड़ी मज़दूर हूँ"],
        "m": ["मैं दिहाड़ी मज़दूरी करता हूँ"],
        "f": ["मैं दिहाड़ी मज़दूरी करती हूँ"],
    },
    "occ:self_employed": {"any": ["मेरी अपनी छोटी दुकान है", "मेरा अपना छोटा कारोबार है"]},
    "occ:salaried": {
        "any": ["मेरी एक नौकरी है"],
        "m": ["मैं एक निजी कंपनी में नौकरी करता हूँ"],
        "f": ["मैं एक निजी कंपनी में नौकरी करती हूँ"],
    },
    "occ:unemployed": {"any": ["मैं बेरोज़गार हूँ", "मेरे पास अभी कोई काम नहीं है"]},
    "occ:student": {"any": ["मेरी पढ़ाई चल रही है"], "m": ["मैं छात्र हूँ"], "f": ["मैं छात्रा हूँ"]},
    "occ:homemaker": {
        "any": ["मेरा काम घर और परिवार की देखभाल करना है"],
        "m": ["मैं घर संभालता हूँ"],
        "f": ["मैं गृहिणी हूँ", "मैं घर संभालती हूँ"],
    },
    "occ:retired": {"any": ["मैं सेवानिवृत्त हूँ"], "m": ["मैं रिटायर हो चुका हूँ"], "f": ["मैं रिटायर हो चुकी हूँ"]},
}

# Facts about OTHER people. They must never reach the label.
EN_DISTRACTORS = [
    "My son is {n} years old and works in {st2}.",
    "My neighbour earns about ₹{x} a month.",
    "My brother lives in {st2}.",
    "My daughter is {n} years old.",
    "A friend of mine is {n} and gets a pension.",
]
HI_DISTRACTORS = [
    "मेरा बेटा {n} साल का है और {st2} में काम करता है।",
    "पड़ोसी की महीने की कमाई करीब {x} रुपये है।",
    "मेरा भाई {st2} में रहता है।",
    "मेरी बेटी {n} साल की है।",
    "मेरे एक दोस्त की उम्र {n} साल है और उसे पेंशन मिलती है।",
]

EN_FILLERS = ["Hello,", "Sir,", "Please help me.", "I need to know which schemes I can get.",
              "I heard there are some pension schemes.", "My neighbour told me to ask here.",
              "The village office said to apply online."]
HI_FILLERS = ["नमस्ते,", "कृपया मदद करें।", "मुझे जानना है कि मुझे कौन सी योजना मिल सकती है।",
              "पड़ोसी ने कहा कि यहाँ पूछ लो।", "ऑनलाइन आवेदन करना है।"]

# Sentences with no fact in them. They must never produce a field (v2 read "all is well in the family"
# as married and not disabled).
EN_NOFACT = ["Everything is fine at home.", "We manage somehow.", "I am worried about the future.",
             "It has been a hard year.", "I do not know where to start.", "Life goes on."]
HI_NOFACT = ["परिवार में सब ठीक है।", "घर में सब ठीक चल रहा है।", "आगे की चिंता रहती है।",
             "यह साल बहुत कठिन रहा।", "समझ नहीं आ रहा कहाँ से शुरू करूँ।", "गुज़ारा किसी तरह चल रहा है।"]
EN_REQUESTS = ["Please tell me about pension schemes.", "Which schemes can I apply for?",
               "I want to know about government help.", "Is there any scheme for people like us?"]
HI_REQUESTS = ["पेंशन योजनाओं के बारे में बताइए।", "कौन सी योजनाएँ उपलब्ध हैं?",
               "सरकारी मदद के बारे में जानकारी चाहिए।", "हमारे जैसे लोगों के लिए कोई योजना है क्या?"]

ONES = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}
DEVANAGARI = str.maketrans("0123456789", "०१२३४५६७८९")


def age_in_words(n):
    if n < 20 or n > 99:
        return str(n)
    return TENS[n // 10] + (" " + ONES[n % 10] if n % 10 else "")


# ---------------------------------------------------------------------------
# People
# ---------------------------------------------------------------------------

def sample_person(rng):
    gender = rng.choice(["male", "female"])
    r = rng.random()
    age = rng.randint(18, 30) if r < 0.2 else rng.randint(31, 59) if r < 0.55 else rng.randint(60, 90)

    if age < 22:
        marital = "unmarried" if rng.random() < 0.85 else "married"
    else:
        weights = {"unmarried": 10, "married": 55, "widowed": 25 if age >= 35 else 0, "divorced": 10}
        marital = rng.choices(list(weights), weights=list(weights.values()))[0]

    if age >= 60:
        occ_w = {"retired": 40, "farmer": 15, "daily_wage_worker": 10, "homemaker": 15 if gender == "female" else 0,
                 "self_employed": 10, "unemployed": 10}
    elif age >= 31:
        occ_w = {"farmer": 20, "daily_wage_worker": 20, "self_employed": 15, "salaried": 20, "unemployed": 10,
                 "homemaker": 20 if gender == "female" else 0, "retired": 3 if age >= 55 else 0}
    else:
        occ_w = {"student": 35 if age <= 27 else 0, "unemployed": 20, "daily_wage_worker": 15, "salaried": 15,
                 "self_employed": 10, "farmer": 10, "homemaker": 10 if gender == "female" else 0}
    occupation = rng.choices(list(occ_w), weights=list(occ_w.values()))[0]

    if rng.random() < 0.5:
        income_kind, income = "m", 12 * rng.randrange(1000, 60001, 500)
    else:
        income_kind, income = "y", rng.randrange(30000, 900001, 5000)

    return {
        "age": age,
        "gender": gender,
        "state": rng.choice(list(STATES)),
        "area": rng.choice(ENUMS["area"]),
        "marital_status": marital,
        "annual_income_inr": income,
        "category": rng.choices(ENUMS["category"], weights=[30, 30, 22, 18])[0],
        "disability_percent": 0 if rng.random() < 0.7 else rng.choice([25, 30, 40, 45, 50, 60, 70, 75, 80, 90]),
        "bpl_card": rng.random() < 0.5,
        "occupation": occupation,
        "_income_kind": income_kind,
    }


def money(rng, n, lang):
    if lang == "en":
        if n >= 100000 and n % 10000 == 0 and rng.random() < 0.5:
            x = f"{n / 100000:g}"
            return f"{x} lakh" + (rng.choice(["", " rupees"]) if x == "1" else rng.choice(["", "s", " rupees"]))
        style = rng.random()
        num = f"{n:,}" if style < 0.45 else str(n) if style < 0.85 else (f"{n // 1000}k" if n % 1000 == 0 else str(n))
        return rng.choice([f"₹{num}", f"Rs {num}", f"Rs.{num}", f"{num} rupees"])
    if n >= 100000 and n % 10000 == 0 and rng.random() < 0.5:
        return f"{n / 100000:g} लाख रुपये"
    num = f"{n:,}" if rng.random() < 0.4 else str(n)
    return rng.choice([f"{num} रुपये", f"₹{num}", f"{num} रुपए"])


def phrasing_key(field, person):
    v = person[field]
    if field == "area":
        return f"area:{v}"
    if field == "marital_status":
        return f"marital:{v}"
    if field == "annual_income_inr":
        return f"income:{person['_income_kind']}"
    if field == "category":
        return f"category:{v}"
    if field == "disability_percent":
        return "disability:zero" if v == 0 else "disability:pos"
    if field == "bpl_card":
        return f"bpl:{'true' if v else 'false'}"
    if field == "occupation":
        return f"occ:{v}"
    return field  # age, gender, state


def render_clause(rng, lang, field, person, gender_stated, prefer_gendered=False):
    table = (EN if lang == "en" else HI)[phrasing_key(field, person)]
    g = "m" if person["gender"] == "male" else "f"
    pool = list(table.get("any", []))
    gendered = table.get(g, []) if gender_stated else []
    revealed = False
    if gendered and (not pool or rng.random() < (0.85 if prefer_gendered else 0.5)):
        pool, revealed = gendered, True
    if field == "gender":
        pool, revealed = table[g], True
    template = rng.choice(pool)

    age = person["age"]
    age_text = age_in_words(age) if (lang == "en" and rng.random() < 0.08) else str(age)
    fields = {
        "age": age_text,
        "state": person["state"] if lang == "en" else STATES[person["state"]],
        "p": person["disability_percent"],
        "amt": money(rng, person["annual_income_inr"] // (12 if person["_income_kind"] == "m" else 1), lang)
        if field == "annual_income_inr" else "",
    }
    return template.format(**fields), revealed


def fused_area_state(rng, lang, person):
    """One clause that carries both area and state ("we live in rural Tamil Nadu")."""
    rural = person["area"] == "rural"
    if lang == "en":
        pool = (["we live in rural {s}", "I'm from a village in {s}", "our home is in a village in {s}"] if rural
                else ["we live in urban {s}", "I'm from a city in {s}", "our home is in a city in {s}"])
        return rng.choice(pool).format(s=person["state"])
    pool = (["हम {s} के गाँव में रहते हैं", "हमारा घर {s} के एक गाँव में है"] if rural
            else ["हम {s} के शहर में रहते हैं", "हमारा घर {s} के एक शहर में है"])
    return rng.choice(pool).format(s=STATES[person["state"]])


def day_rate_clause(rng, lang):
    """A daily wage cannot be turned into a yearly income, so the income label stays null."""
    x = rng.randrange(250, 900, 25)
    if lang == "en":
        return rng.choice(["I earn around {x} rupees a day", "my daily wage is about ₹{x}"]).format(x=x)
    return rng.choice(["मेरी दिन की मज़दूरी लगभग {x} रुपये है", "रोज़ की कमाई करीब {x} रुपये है"]).format(x=x)


def make_example(rng, lang):
    person = sample_person(rng)
    k = rng.randint(3, 7)
    stated = [f for f in FIELDS if f != "gender" and rng.random() < 0.4]
    while len(stated) < k - 1:
        extra = rng.choice([f for f in FIELDS if f != "gender"])
        if extra not in stated:
            stated.append(extra)
    gender_stated = rng.random() < 0.45
    # Half of the time gender shows only through wording ("I am a widow", Hindi "रहती हूँ"),
    # the rest of the time through an explicit statement ("I am a woman").
    explicit = gender_stated and rng.random() < 0.4
    render_fields = stated + (["gender"] if explicit else [])
    rng.shuffle(render_fields)

    clauses, revealed_any = [], False
    if "area" in render_fields and "state" in render_fields and rng.random() < 0.35:
        render_fields = [f for f in render_fields if f not in ("area", "state")]
        clauses.append(fused_area_state(rng, lang, person))
    for f in render_fields:
        text, revealed = render_clause(rng, lang, f, person, gender_stated,
                                       prefer_gendered=gender_stated and not explicit)
        clauses.append(text)
        revealed_any = revealed_any or revealed
    if gender_stated and not revealed_any:
        text, _ = render_clause(rng, lang, "gender", person, True)
        clauses.insert(rng.randrange(len(clauses) + 1), text)

    label = empty()
    for f in stated:
        label[f] = person[f]
    if gender_stated:
        label["gender"] = person["gender"]
    if (person["occupation"] == "daily_wage_worker" and "occupation" in stated
            and "annual_income_inr" not in stated and rng.random() < 0.3):
        clauses.insert(rng.randrange(len(clauses) + 1), day_rate_clause(rng, lang))

    others = [s for s in STATES if s != person["state"]]
    if rng.random() < 0.3:
        pool = EN_DISTRACTORS if lang == "en" else HI_DISTRACTORS
        tpl = rng.choice(pool)
        child = any(w in tpl for w in ("son", "daughter", "बेटा", "बेटी"))
        while child and person["age"] < 40:  # too young to have a grown child
            tpl = rng.choice(pool)
            child = any(w in tpl for w in ("son", "daughter", "बेटा", "बेटी"))
        n = rng.randint(18, min(person["age"] - 18, 45)) if child else rng.randint(20, 80)
        clauses.insert(rng.randrange(len(clauses) + 1), tpl.format(
            n=n, st2=(rng.choice(others) if lang == "en" else STATES[rng.choice(others)]),
            x=rng.randrange(5000, 90000, 500)).rstrip(".।"))

    if rng.random() < 0.22:
        sentence = rng.choice(EN_NOFACT if lang == "en" else HI_NOFACT).rstrip(".।")
        clauses.insert(rng.randrange(len(clauses) + 1), sentence)

    stop = "." if lang == "en" else "।"
    if lang == "en":
        body = rng.choice([". ", ". ", ", and ", "; "]).join(c[0].upper() + c[1:] if c else c for c in clauses)
    else:
        body = rng.choice(["। ", "। ", ", और "]).join(clauses)
    parts = [body + stop]
    if rng.random() < 0.5:
        filler = rng.choice(EN_FILLERS if lang == "en" else HI_FILLERS)
        parts = [filler, parts[0]] if rng.random() < 0.7 else [parts[0], filler]
    text = " ".join(parts)

    if lang == "en":
        if rng.random() < 0.2:
            text = text.lower()
        if rng.random() < 0.15:
            text = text.replace(".", "").replace(",", "")
    elif rng.random() < 0.25:
        text = text.translate(DEVANAGARI)

    assert not validate(label), (label, validate(label))
    return {"lang": lang, "text": text, "label": label}


def make_empty_example(rng, lang):
    """A message that states no fact. The answer is {}: nothing must be invented."""
    en = lang == "en"
    pool = (EN_FILLERS + EN_NOFACT + EN_REQUESTS) if en else (HI_FILLERS + HI_NOFACT + HI_REQUESTS)
    parts = rng.sample(pool, rng.randint(1, 3))
    return {"lang": lang, "text": " ".join(parts), "label": empty()}


def build(n, seed, avoid=frozenset()):
    rng = random.Random(seed)
    seen, rows = set(avoid), []
    while len(rows) < n:
        lang = "en" if rng.random() < 0.5 else "hi"
        row = make_empty_example(rng, lang) if rng.random() < 0.05 else make_example(rng, lang)
        if row["text"] in seen:
            continue
        seen.add(row["text"])
        rows.append(row)
    return rows


def write(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for i, r in enumerate(rows):
            fh.write(json.dumps({"id": f"{path.stem}-{i}", **r}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    train = build(args.n_train, args.seed)
    val = build(args.n_val, args.seed + 1, avoid={r["text"] for r in train})
    write(out / "train.jsonl", train)
    write(out / "val.jsonl", val)
    print(f"wrote {len(train)} train, {len(val)} val to {out}/")


if __name__ == "__main__":
    main()
