"""Live demo: English or Hindi text in, ten-field JSON out (null = not stated). Runs on CPU, about 10 s a reply.

    pip install gradio torch transformers peft
    python demo/app.py                              # fetches the adapter from the Hugging Face Hub
    HAQSE_ADAPTER=adapters/v2 python demo/app.py    # or use a local adapter folder
"""

import json
import os
import sys
from pathlib import Path

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from schema import build_messages  # noqa: E402

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = os.environ.get("HAQSE_ADAPTER", "JayaHareeswarReddy/haqse-extract-qlora")

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
model = PeftModel.from_pretrained(model, ADAPTER).eval()

EXAMPLES = [
    ["I'm Ravi, 52, from Sikkim. I grow cardamom on our family land and we earn about 90,000 rupees a year."],
    ["I'm a 45 year old farmer from Maharashtra. Household income is around 1.5 lakh per year. We have a BPL card."],
    ["I'm 70. My son is 35 and works in Maharashtra. We live in Uttar Pradesh."],
    ["मेरी उम्र 65 साल है और मैं एक विधवा हूँ। मैं बिहार के एक गाँव में रहती हूँ।"],
    ["मैं विधवा हूँ, उम्र ६८ वर्ष, हिमाचल प्रदेश के गाँव में रहती हूँ। मुझे कोई विकलांगता नहीं है।"],
    ["Please tell me about pension schemes."],
]


def extract(text):
    text = (text or "").strip()
    if not text:
        return {}, ""
    prompt = tok.apply_chat_template(build_messages(text), tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=200, do_sample=False, pad_token_id=tok.pad_token_id)
    reply = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    try:
        return json.loads(reply), reply
    except ValueError:
        return {"error": "the reply was not valid JSON"}, reply


with gr.Blocks(title="HaqSe-Extract") as demo:
    gr.Markdown("# HaqSe-Extract\nFacts a person **states** about themselves, as JSON. `null` means the text does not say.")
    box = gr.Textbox(label="Describe the situation", lines=4)
    go = gr.Button("Extract", variant="primary")
    parsed = gr.JSON(label="Extracted facts")
    raw = gr.Textbox(label="Raw model reply", lines=3)
    go.click(extract, box, [parsed, raw])
    box.submit(extract, box, [parsed, raw])
    gr.Examples(EXAMPLES, inputs=box)
    gr.Markdown("This extracts facts only. It does not decide eligibility for any scheme, and it can still make mistakes.")

if __name__ == "__main__":
    demo.launch()
