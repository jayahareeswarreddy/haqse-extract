"""QLoRA fine-tune of Qwen2.5-1.5B-Instruct for HaqSe-Extract (v3: the answer is the compact JSON, only stated fields).

    python train.py --out out                       # Kaggle T4: 4-bit base + LoRA adapter
    python train.py --out out --no-4bit --model Qwen/Qwen2.5-0.5B-Instruct --max-steps 4 --limit 32   # CPU smoke test

The loss is computed on the JSON answer only (the prompt tokens are masked), so
the model is trained to produce the schema, not to imitate the user's wording.
Saves the LoRA adapter, the tokenizer and the loss history to --out.
"""

import argparse
import inspect
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForSeq2Seq,
                          Trainer, TrainingArguments)

from schema import build_messages, to_compact_json

MAX_LEN = 640


def encode(tok, row):
    prompt = tok.apply_chat_template(build_messages(row["text"]), tokenize=False, add_generation_prompt=True)
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tok(to_compact_json(row["label"]) + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (prompt_ids + answer_ids)[:MAX_LEN]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:MAX_LEN]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def load_rows(path, limit=None):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return rows[:limit] if limit else rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--out", default="out")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--limit", type=int, help="use only the first N rows (smoke tests)")
    ap.add_argument("--no-4bit", action="store_true", help="plain LoRA in float32 (CPU smoke test)")
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train = Dataset.from_list([encode(tok, r) for r in load_rows(args.train, args.limit)])
    val = Dataset.from_list([encode(tok, r) for r in load_rows(args.val, min(args.limit or 300, 300))])
    longest = max(len(x) for x in train["input_ids"])
    print(f"train {len(train)}  val {len(val)}  longest sequence {longest} tokens (cap {MAX_LEN})", flush=True)

    cuda = torch.cuda.is_available()
    kwargs = {}
    if not args.no_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["torch_dtype"] = torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if not args.no_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    steps_per_epoch = max(1, len(train) // (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(0.03 * total_steps))  # an int works in every transformers version

    wanted = dict(
        output_dir=str(Path(args.out) / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        fp16=cuda and not args.no_4bit,
        optim="paged_adamw_8bit" if not args.no_4bit else "adamw_torch",
        gradient_checkpointing=not args.no_4bit,
        group_by_length=True,
        logging_steps=10 if args.max_steps < 0 else 1,
        eval_strategy="steps" if args.max_steps < 0 else "no",
        eval_steps=250,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        use_cpu=not cuda,
    )
    # transformers renames and removes TrainingArguments settings between versions.
    # Purely optional ones (speed, logging) may be dropped; anything else must exist.
    optional = {"group_by_length", "eval_strategy", "eval_steps", "report_to", "use_cpu"}
    known = set(inspect.signature(TrainingArguments).parameters)
    missing = sorted(k for k in wanted if k not in known)
    if set(missing) - optional:
        raise SystemExit(f"this transformers version lacks required settings: {sorted(set(missing) - optional)}")
    if missing:
        print(f"note: this transformers version ignores optional settings {missing}", flush=True)
    training_args = TrainingArguments(**{k: v for k, v in wanted.items() if k in known})
    trainer = Trainer(model=model, args=training_args, train_dataset=train, eval_dataset=val,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    trainer.train()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    (out / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1), encoding="utf-8")
    print(f"saved adapter and log to {out}/", flush=True)


if __name__ == "__main__":
    main()
