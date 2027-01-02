# HaqSe-Extract

A small fine-tuned model that reads a person's situation in **English or Hindi** and returns the facts they state as JSON,
**leaving out everything the text does not say**. It is the "understand the person" half of an eligibility checker for
Indian welfare and pension schemes: a wrong guess here could tell someone they qualify for something they do not, so the
number this project optimises is how often the model *invents* a value.

```
"I'm Ravi, 52, from Sikkim. I grow cardamom on our family land and we earn about 90,000 rupees a year."
{"age": 52, "state": "Sikkim", "annual_income_inr": 90000, "occupation": "farmer"}

"मैं विधवा हूँ, उम्र ६८ वर्ष, हिमाचल प्रदेश के गाँव में रहती हूँ। मुझे कोई विकलांगता नहीं है।"
{"age": 68, "gender": "female", "state": "Himachal Pradesh", "area": "rural", "marital_status": "widowed", "disability_percent": 0}

"Hello, I would like some help. Nothing much to tell really; life goes on."
{}
```

(Real outputs of the current version on its test messages.) Ten possible fields: age, gender, state (all 36 states and union
territories), area (rural/urban), marital status, annual household income (monthly figures are multiplied by 12),
category (general/OBC/SC/ST), disability percent (`0` means "I have no disability"), BPL card and occupation. A field is
written only when the message states it.

- **Model:** LoRA adapter on Qwen2.5-1.5B-Instruct, trained with QLoRA on a free Kaggle T4 GPU
  ([model](https://huggingface.co/JayaHareeswarReddy/haqse-extract-qlora))
- **Data:** 6,000 synthetic training examples from `generate.py`
  ([dataset](https://huggingface.co/datasets/JayaHareeswarReddy/haqse-extract-data))
- **Results explorer:** [Space](https://huggingface.co/spaces/JayaHareeswarReddy/haqse-extract), a static page that shows the
  correct answer, the untuned model, v2 and v3 side by side for all 119 hand-written test messages (recorded results,
  not a live model: Hugging Face now charges for hosting Gradio apps)
- **Live demo:** `python demo/app.py` runs the model on your own CPU (about 10 seconds per reply)

## Versions

This is **v3**. v1 and v2 (which always wrote all ten fields, with `null` for unstated ones) are kept: the v2 model and
data are on the `v2` branch of the Hugging Face repos, and their scores are in `results/`. v3 changes three things:

1. **Compact output.** It writes only the stated fields, so a reply is about half as long (39 tokens against 69 on
   average) and much faster to generate.
2. **More and cleaner training data.** All 36 states and union territories (v2 knew 20), sentences that state no fact ("everything
   is fine in the family") so the model learns not to read facts into them, messages with an empty answer, and more Devanagari digits.
3. **A new final test set** of 50 hand-written messages, written before v3 was trained.

![The results explorer: the correct answer, the untuned model, v2 and v3 side by side for every test message](docs/explorer.png)

*The [results explorer](https://huggingface.co/spaces/JayaHareeswarReddy/haqse-extract) shows all 119 hand-written test messages with every mistake marked.*

## Results

Scored on the **50 new hand-written messages** (25 English, 25 Hindi). Same prompt for each model, greedy decoding, T4 GPU.

| | untuned | untuned + detailed prompt | v2 | **v3** |
|---|---|---|---|---|
| all fields right | 12.0% (6 of 50) | 12.0% (6 of 50) | 64.0% (32 of 50) | **80.0% (40 of 50)** |
| individual fields right | 71.6% | 70.6% | 95.2% | **98.0%** |
| stated facts found | 59.0% | 72.3% | 92.2% | **94.6%** |
| **invented a value for an unstated field** | 22.2% | 30.2% | 3.3% | **0.3%** |
| reply valid (known keys, allowed values) | 14% | 56% | 92% | 90% |

"Untuned + detailed prompt" gives the base model the allowed values and a worked example; it guesses *more*, so the gain comes
from training, not from a better prompt. With 50 cases the 80% has a 95% interval of roughly **67 to 89%**.

### Not a clean win, so here is the full picture

| hand-written set | messages | v2 all right | v3 all right |
|---|---|---|---|
| final test (new in v3) | 50 | 64.0% | **80.0%** |
| development set B (v2's final test) | 32 | **90.6%** | 71.9% |
| development set A | 37 | 83.8% | **86.5%** |
| **all three** | **119** | 77.3% (interval 69 to 84%) | **79.8%** (72 to 86%) |

- **Overall accuracy is about the same.** The intervals overlap heavily, so I do not claim v3 is more accurate.
- **v3 invents far fewer values:** across all 119 messages it wrote a value for **2 of 759 unstated fields**, against 14 for v2
  and 172 for the untuned model. That is the number the project exists for.
- **The 50-message set favours v3 by design.** It includes the kinds of mistake v2 made (Devanagari digits, sentences with no
  facts) and 13 states v2 had never seen. On the older 32-message set v3 is worse (9 messages with a mistake, against 3).
- **v3 is faster**, see below.

### What v3 still gets wrong

- **Values outside the allowed list.** It sometimes writes a profession instead of the allowed category (`"occupation": "nurse"`, `"teacher"`,
  `"daily_welder"`), a city as the state (`"Pune"`), or a key that is not in the schema (`"education"`, `"mobile"`). 5 of 50 replies on the new
  set contain one. Accuracy ignores unknown keys but counts a wrong value as wrong. A fixed ten-key format (v2) prevented this.
- **Too cautious.** It sometimes leaves out a fact that is plainly stated: "I am 80." after a request about senior citizens gave
  no age, and "My daughter is 25 and lives in Mumbai. I am 66 and live in Bihar." gave an empty answer. It also dropped gender
  in "My husband passed away last year..." where v2 got it right.
- **Day rates.** On one Hindi message it turned "350 rupees a day" into a yearly income of 4,200.

How it got here: v1 missed gender unless the text said "I am a woman" (a bug in my data generator, found by reading its
mistakes); v2 fixed that; v3 is the speed-up and the fixes above. Each time the test messages used to find a problem became a
development set, and a fresh set was written before the next model was scored.

## Speed

| | T4 GPU, batches of 16 | laptop CPU, one message at a time |
|---|---|---|
| untuned | 0.30 s per message | n/a |
| v2 | 0.48 s | **28.3 s** (writes 68.5 tokens) |
| v3 | **0.32 s** | **8.4 s** (writes 26.8 tokens) |

The CPU figures use the same 8 messages. Two of them state nothing, so v3 answers `{}` in about 2 seconds, which flatters the average; a
typical message with several facts takes **11 to 12 seconds** on v3 (about 2.4 times faster than v2). PyTorch's dynamic int8
compression was tested and rejected: it shrinks the weights from 6.2 GB to 2.5 GB but breaks the model (0 of 8 replies correct).

## Limits

- The training data is synthetic. It teaches the format and the "do not guess" rule well, but real messages are messier than my
  templates. The test sets are small (119 messages in total), so differences of a few points are noise.
- Ten fields, English and Devanagari Hindi only. No romanised Hindi, no other languages.
- The Hindi phrasings are mine and have not been reviewed by a native speaker (`review/` holds a file for that).
- This extracts facts from text. It does **not** decide eligibility for anything, and its output should be checked before anyone relies on it.

## Reproduce

```bash
pip install pytest && pytest -q                      # 35 tests: schema, scoring, generator invariants
python generate.py --n-train 6000 --n-val 300 --seed 7
python testset.py                                    # validates and writes the three hand-written test sets
```

Training and scoring ran on a Kaggle T4 via `kaggle_run.py` (about 41 minutes of training for one pass over the 6,000 examples).
`train.py` is a QLoRA fine-tune with the loss on the answer only; `evaluate.py` scores any model or adapter with `metrics.py`
(`--prompt-version 2` scores v2 with the prompt it was trained on); `cpu_bench.py` times a model on the CPU. Raw model replies for
every run are in `results/`, so each mistake above can be read, not just counted.

| file | what it does |
|---|---|
| `schema.py` | the ten fields, allowed values, prompts, validation |
| `generate.py` | synthetic English and Hindi examples with exact labels |
| `testset.py` | the 37 + 32 + 50 hand-written test cases |
| `metrics.py` | scoring, including the invented-value rate |
| `train.py`, `evaluate.py`, `kaggle_run.py` | training and scoring |
| `cpu_bench.py` | times a model on the CPU |
| `quantize_bench.py` | merges the adapter and tests int8 compression on CPU (rejected) |
| `demo/app.py` | local live demo (Gradio) |
| `explorer/build.py` | builds the static results-explorer page |
| `results/` | v1, v2 and v3 scores with every raw reply |

MIT licence. The base model, Qwen2.5-1.5B-Instruct, is Apache-2.0.
