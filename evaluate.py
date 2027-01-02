"""Run a model over a labelled JSONL file and score it with metrics.py.

    python evaluate.py --model Qwen/Qwen2.5-1.5B-Instruct --data data/test.jsonl --name base
    python evaluate.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter OUT_DIR --data data/test.jsonl data/val.jsonl --name tuned

Greedy decoding, the same chat messages as training (schema.build_messages).
Writes results/<name>.json with the summary and every raw model reply, so the
errors can be read, not just counted.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from metrics import report, score
from schema import build_messages


def load(model_id, adapter, dtype):
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"torch_dtype": dtype}
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


@torch.no_grad()
def generate(model, tok, texts, max_new_tokens, detailed=False, version=3):
    prompts = [tok.apply_chat_template(build_messages(t, detailed, version), tokenize=False, add_generation_prompt=True) for t in texts]
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True) for o in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter")
    ap.add_argument("--data", nargs="+", default=["data/test.jsonl"])
    ap.add_argument("--limit", type=int, help="only the first N rows of each file")
    ap.add_argument("--name", required=True)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--prompt-version", type=int, default=3, choices=[2, 3], help="2 = the full-output prompt v1 and v2 were trained with")
    ap.add_argument("--detailed-prompt", action="store_true", help="baseline with allowed values and an example in the prompt")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    args = ap.parse_args()

    dtype = {"auto": torch.float16 if torch.cuda.is_available() else torch.float32,
             "float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    model, tok = load(args.model, args.adapter, dtype)

    results = {}
    for path in args.data:
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        if args.limit:
            rows = rows[: args.limit]
        outputs, start = [], time.time()
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i : i + args.batch_size]
            outputs += generate(model, tok, [r["text"] for r in batch], args.max_new_tokens, args.detailed_prompt, args.prompt_version)
            done = len(outputs)
            print(f"[{Path(path).stem}] {done}/{len(rows)}  {(time.time() - start) / done:.1f}s/example", flush=True)
        scored = [{"id": r["id"], "lang": r["lang"], "probe": r.get("probe"), "text": r["text"],
                   "gold": r["label"], "output": o} for r, o in zip(rows, outputs)]
        result = score(scored)
        result["seconds_per_example"] = round((time.time() - start) / len(rows), 2)
        result["examples"] = scored
        results[Path(path).stem] = result
        print("\n" + report(f"{args.name} on {Path(path).stem}", result) + "\n", flush=True)

    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / f"{args.name}.json").write_text(
        json.dumps({"model": args.model, "adapter": args.adapter, "results": results}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"wrote results/{args.name}.json")


if __name__ == "__main__":
    main()
