"""Hand-written test set: realistic messages the generator never produced.

These are written by hand, not sampled from templates, so the accuracy numbers
measure whether the model learned the task rather than the generator's
phrasing. Each case also probes something specific:

  ambiguity   - a daily wage with no way to convert it to a yearly income, so
                the right answer is null, not a guess
  distractor  - facts about someone else (a son, a brother) that must be ignored
  negation    - "no disability" is a stated 0, silence is null
  empty       - a message that states nothing; every field must be null
  format      - structured, Hindi-digit and number-in-words inputs

Run:  python testset.py       (validates the labels and writes data/test.jsonl and data/test_final.jsonl)
"""

import json
from pathlib import Path

from schema import FIELDS, empty, validate


def L(**kw):
    label = empty()
    label.update(kw)
    return label


CASES = [
    # ---- English ----------------------------------------------------------
    ("en", "I am 67 years old, a widow living in a village in Telangana. My son sends me about ₹3,000 a month.",
     L(age=67, gender="female", state="Telangana", area="rural", marital_status="widowed", annual_income_inr=36000),
     "distractor"),
    ("en", "Hi, I'm a 45 year old farmer from Maharashtra. We have 3 acres. Household income is around 1.5 lakh per year. We do have a BPL card.",
     L(age=45, state="Maharashtra", annual_income_inr=150000, bpl_card=True, occupation="farmer"), "format"),
    ("en", "I'm single and unemployed, 24 years old, living in the city in Karnataka. I don't have any disability.",
     L(age=24, state="Karnataka", area="urban", marital_status="unmarried", disability_percent=0, occupation="unemployed"),
     "negation"),
    ("en", "I'm a widow, 58, from Odisha, belong to a scheduled caste family and I have no job.",
     L(age=58, gender="female", state="Odisha", marital_status="widowed", category="sc", occupation="unemployed"), "format"),
    ("en", "I work as a daily wage labourer. I earn around 400 rupees a day.",
     L(occupation="daily_wage_worker"), "ambiguity"),
    ("en", "I am a 30 percent disabled man, 41, and my family earns Rs 8000 per month.",
     L(age=41, gender="male", annual_income_inr=96000, disability_percent=30), "format"),
    ("en", "We are OBC, live in rural Tamil Nadu. I'm a 35 year old homemaker with two kids. Our family earns ₹12,000 a month.",
     L(age=35, state="Tamil Nadu", area="rural", annual_income_inr=144000, category="obc", occupation="homemaker"), "format"),
    ("en", "I'm 19, studying in college, from an ST family in Jharkhand. Family income is about ₹90,000 a year.",
     L(age=19, state="Jharkhand", annual_income_inr=90000, category="st", occupation="student"), "format"),
    ("en", "Retired government clerk, 63, living in the city in Kerala. Pension is ₹15,000 a month. We are not BPL.",
     L(age=63, state="Kerala", area="urban", annual_income_inr=180000, bpl_card=False, occupation="retired"), "format"),
    ("en", "I am a divorced woman aged 40. I run a small tailoring shop. I live in a village in Rajasthan.",
     L(age=40, gender="female", state="Rajasthan", area="rural", marital_status="divorced", occupation="self_employed"),
     "format"),
    ("en", "I'm 70. My son is 35 and works in Maharashtra. We live in Uttar Pradesh.",
     L(age=70, state="Uttar Pradesh"), "distractor"),
    ("en", "Please tell me about pension schemes.", L(), "empty"),
    ("en", "I am 52, married, general category, salaried employee, living in an urban area of Punjab, household income 6 lakh a year.",
     L(age=52, state="Punjab", area="urban", marital_status="married", annual_income_inr=600000, category="general",
       occupation="salaried"), "format"),
    ("en", "I have a BPL card and no disability. That's all I can say.", L(disability_percent=0, bpl_card=True), "negation"),
    ("en", "I am sixty years old and we are from West Bengal.", L(age=60, state="West Bengal"), "format"),
    ("en", "monthly income twelve thousand rupees, farmer, 55, andhra pradesh",
     L(age=55, state="Andhra Pradesh", annual_income_inr=144000, occupation="farmer"), "format"),
    ("en", "I am 29 and my spouse and I earn 30k monthly in total. We live in urban Gujarat.",
     L(age=29, state="Gujarat", area="urban", marital_status="married", annual_income_inr=360000), "format"),
    ("en", "Age: 66, Female, Assam, rural, ST, disability 80%",
     L(age=66, gender="female", state="Assam", area="rural", category="st", disability_percent=80), "format"),
    ("en", "My brother lives in Delhi and my neighbour is on a pension. I am 61 and unemployed.",
     L(age=61, occupation="unemployed"), "distractor"),
    ("en", "I lost my spouse last year. I am 72 and I am not disabled in any way.",
     L(age=72, marital_status="widowed", disability_percent=0), "negation"),
    ("en", "Our household earns 2 lakhs a year and I am a daily wage worker in Bihar, 38 years old.",
     L(age=38, state="Bihar", annual_income_inr=200000, occupation="daily_wage_worker"), "format"),
    # ---- Hindi ------------------------------------------------------------
    ("hi", "मेरी उम्र 65 साल है और मैं एक विधवा हूँ। मैं बिहार के एक गाँव में रहती हूँ।",
     L(age=65, gender="female", state="Bihar", area="rural", marital_status="widowed"), "format"),
    ("hi", "मैं किसान हूँ, उम्र 50 साल। हमारी सालाना आमदनी 80000 रुपये है।",
     L(age=50, annual_income_inr=80000, occupation="farmer"), "format"),
    ("hi", "मुझे 40 प्रतिशत विकलांगता है। मैं मध्य प्रदेश में रहता हूँ। मेरे पास बीपीएल कार्ड है।",
     L(gender="male", state="Madhya Pradesh", disability_percent=40, bpl_card=True), "format"),
    ("hi", "नमस्ते, मैं 28 साल का हूँ, बेरोज़गार हूँ और शहर में रहता हूँ। मेरा परिवार महीने में 10000 रुपये कमाता है।",
     L(age=28, gender="male", area="urban", annual_income_inr=120000, occupation="unemployed"), "format"),
    ("hi", "हम अनुसूचित जाति से हैं। हमारे पास बीपीएल कार्ड नहीं है।", L(category="sc", bpl_card=False), "negation"),
    ("hi", "मेरे पति का देहांत हो गया है। मेरी उम्र 55 साल है, हरियाणा में रहती हूँ।",
     L(age=55, gender="female", state="Haryana", marital_status="widowed"), "format"),
    ("hi", "मैं छात्रा हूँ, 20 साल की। ओबीसी वर्ग से हूँ।",
     L(age=20, gender="female", category="obc", occupation="student"), "format"),
    ("hi", "मेरा बेटा 30 साल का है और दिल्ली में काम करता है। मेरी उम्र 68 साल है।", L(age=68), "distractor"),
    ("hi", "मैं दिहाड़ी मज़दूर हूँ और महीने में लगभग 9000 रुपये कमाता हूँ। राजस्थान से हूँ।",
     L(gender="male", state="Rajasthan", annual_income_inr=108000, occupation="daily_wage_worker"), "format"),
    ("hi", "कृपया पेंशन योजना के बारे में बताइए।", L(), "empty"),
    ("hi", "मैं रिटायर हो चुका हूँ, उम्र 62 साल, गुजरात के शहर में रहता हूँ, सामान्य वर्ग।",
     L(age=62, gender="male", state="Gujarat", area="urban", category="general", occupation="retired"), "format"),
    ("hi", "मैं 35 साल की गृहिणी हूँ, तलाकशुदा हूँ, छत्तीसगढ़ के गाँव में रहती हूँ।",
     L(age=35, gender="female", state="Chhattisgarh", area="rural", marital_status="divorced", occupation="homemaker"),
     "format"),
    ("hi", "मेरी उम्र ७० साल है, मैं उत्तर प्रदेश में रहता हूँ।", L(age=70, gender="male", state="Uttar Pradesh"), "format"),
    ("hi", "मुझे कोई विकलांगता नहीं है और मेरी शादी हो चुकी है। हम ओबीसी वर्ग से हैं।",
     L(marital_status="married", category="obc", disability_percent=0), "negation"),
    ("hi", "हमारे घर की सालाना कमाई 1.2 लाख रुपये है। मेरा भाई केरल में रहता है। हम झारखंड के गाँव में रहते हैं।",
     L(state="Jharkhand", area="rural", annual_income_inr=120000), "distractor"),
    ("hi", "मेरी अपनी छोटी दुकान है। मैं 44 साल का हूँ और मेरी शादी नहीं हुई है।",
     L(age=44, gender="male", marital_status="unmarried", occupation="self_employed"), "format"),
]

# ---------------------------------------------------------------------------
# Final test set. Written after the first training run showed that the model
# missed gender revealed only by wording, and BEFORE the retrained model was
# scored. The 37 cases above were used to find that bug, so they are a
# development set; these 32 are the headline numbers. "gender_cue" cases reveal
# gender only through wording ("I am a widow", Hindi "रहती हूँ").
# ---------------------------------------------------------------------------
FINAL_CASES = [
    ("en", "I'm a 72 year old retired teacher living in a village in Kerala, general category.",
     L(age=72, state="Kerala", area="rural", category="general", occupation="retired"), "format"),
    ("en", "My name is Lakshmi, I'm 48 and a widow. I work in the fields as a daily labourer in Andhra Pradesh.",
     L(age=48, gender="female", state="Andhra Pradesh", marital_status="widowed", occupation="daily_wage_worker"),
     "gender_cue"),
    ("en", "Disabled since birth, about 65% as per my certificate. 33 years old, unmarried, no job, living in Uttarakhand.",
     L(age=33, state="Uttarakhand", marital_status="unmarried", disability_percent=65, occupation="unemployed"), "format"),
    ("en", "Our household income is ₹5,500 per month and we live in a rural area. We hold a BPL card.",
     L(area="rural", annual_income_inr=66000, bpl_card=True), "format"),
    ("en", "I'm a first-year college student, 18, from a scheduled tribe family. Family income is about 80,000 a year.",
     L(age=18, annual_income_inr=80000, category="st", occupation="student"), "format"),
    ("en", "Hello sir, I want to know about schemes for senior citizens. I am 80.", L(age=80), "format"),
    ("en", "I run a small kirana store in an urban area of Delhi. I'm 39, married, OBC. Monthly earnings roughly 25,000 rupees.",
     L(age=39, state="Delhi", area="urban", marital_status="married", annual_income_inr=300000, category="obc",
       occupation="self_employed"), "format"),
    ("en", "My husband left me and we are divorced now. I'm 34, a homemaker from Haryana.",
     L(age=34, gender="female", state="Haryana", marital_status="divorced", occupation="homemaker"), "gender_cue"),
    ("en", "I have no income at all and I'm not disabled.", L(annual_income_inr=0, disability_percent=0), "negation"),
    ("en", "My daughter is 25 and lives in Mumbai. I am 66 and live in Bihar.", L(age=66, state="Bihar"), "distractor"),
    ("en", "I was a government employee and retired two years ago, aged 62, living in a city in Gujarat. Pension is about 20,000 monthly.",
     L(age=62, state="Gujarat", area="urban", annual_income_inr=240000, occupation="retired"), "format"),
    ("en", "ST, rural Odisha, 55 years, farmer, annual income 70000, BPL yes.",
     L(age=55, state="Odisha", area="rural", annual_income_inr=70000, category="st", bpl_card=True, occupation="farmer"),
     "format"),
    ("en", "I am a man of 45, salaried, living with my wife and two kids in Pune, Maharashtra. Annual income 4.5 lakh.",
     L(age=45, gender="male", state="Maharashtra", marital_status="married", annual_income_inr=450000,
       occupation="salaried"), "gender_cue"),
    ("en", "no disability, no BPL card, 58 years, Punjab", L(age=58, state="Punjab", disability_percent=0, bpl_card=False),
     "negation"),
    ("en", "I stay in West Bengal. I earn 15000 a month and my wife does not work.",
     L(gender="male", state="West Bengal", marital_status="married", annual_income_inr=180000), "gender_cue"),
    ("en", "Please help, I lost my husband last year, I'm only 41 and have two small children. SC family from Tamil Nadu.",
     L(age=41, gender="female", state="Tamil Nadu", marital_status="widowed", category="sc"), "gender_cue"),
    ("hi", "मेरी उम्र 72 साल है, मैं गाँव में रहता हूँ और खेती करता हूँ।",
     L(age=72, gender="male", area="rural", occupation="farmer"), "gender_cue"),
    ("hi", "मैं एक विधवा हूँ और मेरी उम्र 60 साल है। मेरे पास बीपीएल कार्ड है। मैं राजस्थान में रहती हूँ।",
     L(age=60, gender="female", state="Rajasthan", marital_status="widowed", bpl_card=True), "gender_cue"),
    ("hi", "हमारे परिवार की आमदनी महीने में 6000 रुपये है, हम शहर में रहते हैं।",
     L(area="urban", annual_income_inr=72000), "format"),
    ("hi", "मैं 25 साल की हूँ, पढ़ाई कर रही हूँ और अनुसूचित जनजाति से हूँ।",
     L(age=25, gender="female", category="st", occupation="student"), "gender_cue"),
    ("hi", "मुझे 80 प्रतिशत विकलांगता है और मैं बेरोज़गार हूँ। उम्र 38 साल है।",
     L(age=38, disability_percent=80, occupation="unemployed"), "format"),
    ("hi", "मेरी बेटी 22 साल की है। मैं 52 साल का हूँ और झारखंड में रहता हूँ।",
     L(age=52, gender="male", state="Jharkhand"), "distractor"),
    ("hi", "नमस्ते, मुझे पेंशन के बारे में जानकारी चाहिए।", L(), "empty"),
    ("hi", "हम ओबीसी वर्ग से हैं, सालाना आमदनी 1.5 लाख रुपये है और हमारे पास बीपीएल कार्ड नहीं है।",
     L(annual_income_inr=150000, category="obc", bpl_card=False), "negation"),
    ("hi", "मैं दिहाड़ी मज़दूरी करती हूँ और रोज़ 350 रुपये कमाती हूँ। मैं बिहार से हूँ।",
     L(gender="female", state="Bihar", occupation="daily_wage_worker"), "ambiguity"),
    ("hi", "मेरा तलाक हो चुका है और मैं 45 साल की हूँ। मेरी अपनी छोटी दुकान है।",
     L(age=45, gender="female", marital_status="divorced", occupation="self_employed"), "gender_cue"),
    ("hi", "मैं सेवानिवृत्त हूँ। उम्र 67 साल। मध्य प्रदेश के एक शहर में रहता हूँ।",
     L(age=67, gender="male", state="Madhya Pradesh", area="urban", occupation="retired"), "gender_cue"),
    ("hi", "मुझे कोई विकलांगता नहीं है। मेरी शादी हो चुकी है और मैं तेलंगाना के गाँव में रहती हूँ।",
     L(gender="female", state="Telangana", area="rural", marital_status="married", disability_percent=0), "gender_cue"),
    ("hi", "परिवार में सब ठीक है। हम सामान्य वर्ग से हैं।", L(category="general"), "format"),
    ("hi", "मैं ३० साल का हूँ और मेरी महीने की कमाई १२००० रुपये है।",
     L(age=30, gender="male", annual_income_inr=144000), "gender_cue"),
    ("hi", "मेरा भाई गुजरात में रहता है, मैं उत्तराखंड में रहती हूँ। मेरी उम्र 58 साल है।",
     L(age=58, gender="female", state="Uttarakhand"), "distractor"),
    ("hi", "हम अनुसूचित जाति से हैं और हमारे घर की सालाना कमाई 90000 रुपये है।",
     L(annual_income_inr=90000, category="sc"), "format"),
]


# ---------------------------------------------------------------------------
# v3 final test set: 50 new cases, written BEFORE the v3 model was trained or scored. The 32 cases above
# were used to diagnose v2's mistakes, so for v3 they are a second development set; these 50 are the
# headline numbers. They cover the kinds of mistake v2 made (Devanagari digits, sentences that state
# nothing, spouse-implied marriage, similar state names) and states v1 and v2 never saw.
# ---------------------------------------------------------------------------
V3_CASES = [
    # ---- English ------------------------------------------------------------
    ("en", "I'm Ravi, 52, from Sikkim. I grow cardamom on our family land and we earn about 90,000 rupees a year.",
     L(age=52, state="Sikkim", annual_income_inr=90000, occupation="farmer"), "newstate"),
    ("en", "Widowed three years ago. I'm 64 and live in Goa with my daughter's family.",
     L(age=64, state="Goa", marital_status="widowed"), "newstate"),
    ("en", "I am a 38 year old woman living in Nagaland. I work as a nurse in a private clinic. My monthly pay is 22,000.",
     L(age=38, gender="female", state="Nagaland", annual_income_inr=264000, occupation="salaried"), "newstate"),
    ("en", "Hello, I would like some help. Nothing much to tell really; life goes on.", L(), "empty"),
    ("en", "I live in a village near Shimla in Himachal Pradesh. I am 71 and retired from the army.",
     L(age=71, state="Himachal Pradesh", area="rural", occupation="retired"), "newstate"),
    ("en", "OBC. Unmarried. 26. Unemployed. Tripura.",
     L(age=26, state="Tripura", marital_status="unmarried", category="obc", occupation="unemployed"), "newstate"),
    ("en", "My neighbour told me his pension is 8,000 a month. I am 59 and I do not get any pension.", L(age=59), "distractor"),
    ("en", "I have 45% disability from polio. I am 50, live in Manipur and my family earns 7,000 rupees per month.",
     L(age=50, state="Manipur", annual_income_inr=84000, disability_percent=45), "newstate"),
    ("en", "We are a SC family in an urban area of Chandigarh. Household income is 4 lakh a year and we do have a BPL card.",
     L(state="Chandigarh", area="urban", annual_income_inr=400000, category="sc", bpl_card=True), "newstate"),
    ("en", "I am divorced and I take care of my two children by myself. I work as a daily wage labourer at a brick kiln, around 300 rupees a day.",
     L(marital_status="divorced", occupation="daily_wage_worker"), "ambiguity"),
    ("en", "Student here, 21, studying engineering in Meghalaya. Our family earns about 10,000 a month.",
     L(age=21, state="Meghalaya", annual_income_inr=120000, occupation="student"), "newstate"),
    ("en", "I am a widow from Mizoram, seventy-two years old, and I have no disability.",
     L(age=72, gender="female", state="Mizoram", marital_status="widowed", disability_percent=0), "gender_cue"),
    ("en", "My husband passed away last year. I'm 45 and I run a small tailoring shop in Puducherry.",
     L(age=45, gender="female", state="Puducherry", marital_status="widowed", occupation="self_employed"), "gender_cue"),
    ("en", "Income: 18,000/month. Occupation: salaried. Age 34. Married. State: Haryana. Category: General.",
     L(age=34, state="Haryana", marital_status="married", annual_income_inr=216000, category="general", occupation="salaried"), "format"),
    ("en", "I live in the city in Andhra Pradesh and I am 66. My son sends money sometimes but I won't say how much.",
     L(age=66, state="Andhra Pradesh", area="urban"), "noinfo"),
    ("en", "I am male, 47, a farmer in Punjab. We have no BPL card.",
     L(age=47, gender="male", state="Punjab", bpl_card=False, occupation="farmer"), "negation"),
    ("en", "From Ladakh, a village far from Leh. Age 57. I look after sheep and a small field.",
     L(age=57, state="Ladakh", area="rural", occupation="farmer"), "newstate"),
    ("en", "We are ST, we live in a village in Chhattisgarh, and my spouse and I earn 6000 rupees a month between us.",
     L(state="Chhattisgarh", area="rural", marital_status="married", annual_income_inr=72000, category="st"), "spouse"),
    ("en", "I'm 30, a homemaker, married, living in Kerala.",
     L(age=30, state="Kerala", marital_status="married", occupation="homemaker"), "format"),
    ("en", "I don't have a job and I never went to school. I'm 41.", L(age=41, occupation="unemployed"), "format"),
    ("en", "I live alone in Odisha. I'm 70 and I have a BPL card.", L(age=70, state="Odisha", bpl_card=True), "noinfo"),
    ("en", "Family income is below 1 lakh.", L(), "ambiguity"),
    ("en", "I'm a government school teacher, 55, living in an urban area of Gujarat, earning 45,000 per month, married.",
     L(age=55, state="Gujarat", area="urban", marital_status="married", annual_income_inr=540000, occupation="salaried"), "format"),
    ("en", "My disability certificate says 80 percent. I am 29 and unmarried, and I live in Jharkhand.",
     L(age=29, state="Jharkhand", marital_status="unmarried", disability_percent=80), "format"),
    ("en", "Please check my eligibility. Name Suresh, mobile 9800000012, age 62, Telangana.", L(age=62, state="Telangana"), "format"),
    # ---- Hindi --------------------------------------------------------------
    ("hi", "मेरी उम्र ४८ साल है और मैं सिक्किम में रहता हूँ।", L(age=48, gender="male", state="Sikkim"), "digits"),
    ("hi", "मैं एक गृहिणी हूँ, ३६ साल की। हम गोवा में रहते हैं।",
     L(age=36, gender="female", state="Goa", occupation="homemaker"), "digits"),
    ("hi", "नमस्ते। मुझे कुछ जानकारी चाहिए। परिवार में सब ठीक है।", L(), "noinfo"),
    ("hi", "मैं विधवा हूँ, उम्र ६८ वर्ष, हिमाचल प्रदेश के गाँव में रहती हूँ। मुझे कोई विकलांगता नहीं है।",
     L(age=68, gender="female", state="Himachal Pradesh", area="rural", marital_status="widowed", disability_percent=0), "digits"),
    ("hi", "हम ओबीसी हैं और हमारे घर की मासिक आय 8000 रुपये है। हम अरुणाचल प्रदेश में रहते हैं।",
     L(state="Arunachal Pradesh", annual_income_inr=96000, category="obc"), "newstate"),
    ("hi", "मैं बेरोज़गार हूँ। मेरी शादी नहीं हुई है। उम्र २५ साल।",
     L(age=25, marital_status="unmarried", occupation="unemployed"), "digits"),
    ("hi", "मेरा पड़ोसी महीने में 20000 रुपये कमाता है। मेरी कोई पक्की आमदनी नहीं है। मैं 55 साल का हूँ।",
     L(age=55, gender="male"), "distractor"),
    ("hi", "मैं मज़दूरी करता हूँ, रोज़ के 400 रुपये मिलते हैं। उत्तर प्रदेश से हूँ, उम्र 40 साल।",
     L(age=40, gender="male", state="Uttar Pradesh", occupation="daily_wage_worker"), "ambiguity"),
    ("hi", "हम त्रिपुरा के शहर में रहते हैं। मेरे जीवनसाथी काम नहीं करते। मैं पेंशन के लिए पूछ रहा हूँ।",
     L(gender="male", state="Tripura", area="urban", marital_status="married"), "spouse"),
    ("hi", "मेरा बेटा 28 साल का है और बेंगलुरु में नौकरी करता है। मैं 61 साल की हूँ और विधवा हूँ।",
     L(age=61, gender="female", marital_status="widowed"), "distractor"),
    ("hi", "मैं किसान हूँ, महाराष्ट्र के गाँव में रहता हूँ, साल भर में करीब 1.8 लाख रुपये कमाता हूँ।",
     L(gender="male", state="Maharashtra", area="rural", annual_income_inr=180000, occupation="farmer"), "gender_cue"),
    ("hi", "हमारे पास बीपीएल कार्ड है और हम अनुसूचित जनजाति से हैं।", L(category="st", bpl_card=True), "format"),
    ("hi", "मैं 33 साल की हूँ, तलाकशुदा हूँ और किसी दफ़्तर में क्लर्क हूँ।",
     L(age=33, gender="female", marital_status="divorced", occupation="salaried"), "gender_cue"),
    ("hi", "मुझे 60 प्रतिशत विकलांगता है। मैं नगालैंड में रहती हूँ और मेरी उम्र 44 साल है।",
     L(age=44, gender="female", state="Nagaland", disability_percent=60), "newstate"),
    ("hi", "मेरी आमदनी का कोई ठिकाना नहीं है, कभी कुछ आता है कभी कुछ नहीं।", L(), "noinfo"),
    ("hi", "मैं सेवानिवृत्त शिक्षक हूँ, ७४ साल का, चंडीगढ़ में रहता हूँ।",
     L(age=74, gender="male", state="Chandigarh", occupation="retired"), "digits"),
    ("hi", "हमारी सालाना कमाई ९५००० रुपये है। हम शहर में रहते हैं।", L(area="urban", annual_income_inr=95000), "digits"),
    ("hi", "मैं 27 साल की छात्रा हूँ और मणिपुर से हूँ। मेरे पिता किसान हैं।",
     L(age=27, gender="female", state="Manipur", occupation="student"), "distractor"),
    ("hi", "मेरी शादी हो चुकी है, दो बच्चे हैं और हम लद्दाख के एक गाँव में रहते हैं।",
     L(state="Ladakh", area="rural", marital_status="married"), "newstate"),
    ("hi", "मैं 66 साल का हूँ। मुझे कोई बीपीएल कार्ड नहीं मिला है।", L(age=66, gender="male", bpl_card=False), "negation"),
    ("hi", "हम सामान्य वर्ग से हैं, पंजाब में रहते हैं और घर में सब कुछ ठीक है।",
     L(state="Punjab", category="general"), "noinfo"),
    ("hi", "मैं अपनी छोटी सी दुकान चलाती हूँ। उम्र 52 साल।",
     L(age=52, gender="female", occupation="self_employed"), "gender_cue"),
    ("hi", "मेरे घर की मासिक आमदनी १५००० रुपये है और मैं जम्मू और कश्मीर में रहता हूँ।",
     L(gender="male", state="Jammu and Kashmir", annual_income_inr=180000), "digits"),
    ("hi", "कृपया बताइए कि मुझे कौन सी पेंशन मिल सकती है।", L(), "empty"),
    ("hi", "मैं ५० साल की महिला हूँ, गाँव में रहती हूँ और मज़दूरी करती हूँ।",
     L(age=50, gender="female", area="rural", occupation="daily_wage_worker"), "digits"),
]
assert len(V3_CASES) == 50, len(V3_CASES)



def write_cases(path, cases, prefix):
    problems = 0
    with open(path, "w", encoding="utf-8") as fh:
        for i, (lang, text, label, probe) in enumerate(cases):
            errors = validate(label)
            if errors:
                problems += 1
                print(f"{prefix} case {i}: {errors}")
            fh.write(json.dumps({"id": f"{prefix}-{i}", "lang": lang, "probe": probe, "text": text, "label": label},
                                ensure_ascii=False) + "\n")
    return problems


def main():
    out = Path("data")
    out.mkdir(exist_ok=True)
    problems = (write_cases(out / "test.jsonl", CASES, "test")
                + write_cases(out / "test_final.jsonl", FINAL_CASES, "final")
                + write_cases(out / "test_v3.jsonl", V3_CASES, "v3"))
    count = lambda cases, lang: sum(1 for c in cases if c[0] == lang)
    for name, cases in (("dev set A", CASES), ("dev set B (v2 final)", FINAL_CASES), ("v3 final", V3_CASES)):
        print(f"{name}: {len(cases)} cases (en {count(cases, 'en')}, hi {count(cases, 'hi')})")
    print(f"{problems} invalid labels")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
