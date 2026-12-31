"""Merge the LoRA adapter, compress the model to int8 on CPU, and measure speed, size and accuracy.

    python quantize_bench.py --adapter adapters/v2 --data data/test_final.jsonl --name v2-int8 --fp32-timing 6

1. Load the base model in float32 and merge the adapter into it (no extra adapter cost at inference).
2. Time the float32 model on the first --fp32-timing examples.
3. Convert every Linear layer to dynamic int8 (PyTorch, CPU) and run the whole data file.
4. Score the int8 replies with metrics.py and write results/<name>.json.

Dynamic int8 stores weights as 8-bit integers and does the matrix multiplies in integer arithmetic on
the CPU. It needs no GPU and no extra files, which is why it is used here.
"""

import argparse
import io
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from metrics import report, score
from schema import build_messages


def run(model, tok, text, max_new_tokens):
    prompt = tok.apply_chat_template(build_messages(text), tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt")
    start = time.time()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    seconds = time.time() - start
    new = out[0][enc["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True), seconds, len(new)


def size_mb(model, quantized):
    """Size of the weights in MB. The float model is counted from its parameters; the int8 model is
    measured by serialising it, because its packed weights are not ordinary parameters."""
    if not quantized:
        return round(sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6)
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return round(buffer.getbuffer().nbytes / 1e6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", default="data/test_final.jsonl")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--fp32-timing", type=int, default=6, help="time the float32 model on the first N examples")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]

    fp32 = {"examples": 0}
    if args.fp32_timing:
        times, toks = [], []
        for r in rows[: args.fp32_timing]:
            _, sec, n = run(model, tok, r["text"], args.max_new_tokens)
            times.append(sec)
            toks.append(n)
            print(f"fp32 {len(times)}/{args.fp32_timing}: {sec:.1f}s", flush=True)
        fp32 = {"examples": len(times), "seconds_per_example": round(sum(times) / len(times), 1),
                "tokens_per_second": round(sum(toks) / sum(times), 2), "size_mb": size_mb(model, False)}

    model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    scored, times, toks = [], [], []
    for i, r in enumerate(rows):
        out, sec, n = run(model, tok, r["text"], args.max_new_tokens)
        times.append(sec)
        toks.append(n)
        scored.append({"id": r["id"], "lang": r["lang"], "probe": r.get("probe"), "text": r["text"],
                       "gold": r["label"], "output": out})
        print(f"int8 {i + 1}/{len(rows)}: {sec:.1f}s", flush=True)

    result = score(scored)
    result["int8"] = {"examples": len(times), "seconds_per_example": round(sum(times) / len(times), 1),
                      "tokens_per_second": round(sum(toks) / sum(times), 2), "size_mb": size_mb(model, True)}
    result["fp32"] = fp32
    result["examples"] = scored
    print("\n" + report(f"{args.name} (int8, CPU)", result))
    print("fp32:", fp32, "\nint8:", result["int8"])
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{args.name}.json").write_text(json.dumps(
        {"model": args.model, "adapter": args.adapter, "results": {Path(args.data).stem: result}},
        ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
