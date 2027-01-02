"""Time a model on the CPU: seconds per message, tokens written, and accuracy on the same messages.

    python cpu_bench.py --adapter adapters/v2 --prompt-version 2 --data data/test_v3.jsonl --limit 8 --name cpu-v2
    python cpu_bench.py --adapter adapters/v3 --prompt-version 3 --data data/test_v3.jsonl --limit 8 --name cpu-v3

The adapter is merged into the float32 base model first, so no adapter cost is paid at inference.
Each message is timed on its own (batch of one), the way a single visitor would experience it.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from metrics import report, score
from schema import build_messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--prompt-version", type=int, default=3, choices=[2, 3])
    ap.add_argument("--data", default="data/test_v3.jsonl")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8")][: args.limit]
    scored, seconds, written, prompt_tokens = [], [], [], []
    for i, r in enumerate(rows):
        prompt = tok.apply_chat_template(build_messages(r["text"], version=args.prompt_version),
                                         tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt")
        start = time.time()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        seconds.append(time.time() - start)
        new = out[0][enc["input_ids"].shape[1]:]
        written.append(len(new))
        prompt_tokens.append(enc["input_ids"].shape[1])
        text = tok.decode(new, skip_special_tokens=True)
        scored.append({"id": r["id"], "lang": r["lang"], "probe": r.get("probe"), "text": r["text"], "gold": r["label"], "output": text})
        print(f"{i + 1}/{len(rows)}: {seconds[-1]:.1f}s, {written[-1]} tokens", flush=True)

    result = score(scored)
    result["cpu"] = {
        "examples": len(rows),
        "seconds_per_example": round(sum(seconds) / len(seconds), 1),
        "tokens_written_per_example": round(sum(written) / len(written), 1),
        "prompt_tokens": round(sum(prompt_tokens) / len(prompt_tokens)),
        "tokens_per_second": round(sum(written) / sum(seconds), 2),
        "threads": torch.get_num_threads(),
    }
    result["examples"] = scored
    print("\n" + report(args.name, result))
    print("cpu:", result["cpu"])
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{args.name}.json").write_text(json.dumps(
        {"model": args.model, "adapter": args.adapter, "prompt_version": args.prompt_version,
         "results": {Path(args.data).stem: result}}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
