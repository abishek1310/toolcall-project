# Approach 2: Direct Preference Optimization (DPO) with QLoRA.
# Trained from the BASE model (not the SFT model), so it is a separate approach.
# Learns from pairs: the correct tool call (chosen) vs. a corrupted one (rejected),
# built by dpo/build_pairs.py -> data/dpo_train.jsonl.
#
# Laptop smoke test:  python dpo/train.py --n 50 --out results/dpo-test
# L4 real run:        python dpo/train.py --model Qwen/Qwen2.5-7B-Instruct --four_bit --n 0 --out results/dpo
# Resume:             same command + --resume
#
# With LoRA, TRL uses the base model with the adapter switched off as the frozen reference
# model, so no second copy of the 7B model is loaded.
# Evaluate exactly like SFT:  python eval/predict.py --model Qwen/Qwen2.5-7B-Instruct --four_bit --adapter results/dpo ...

import argparse
import json

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
p.add_argument("--data", default="data/dpo_train.jsonl")
p.add_argument("--n", type=int, default=50, help="number of pairs (0 = all)")
p.add_argument("--rank", type=int, default=16)
p.add_argument("--epochs", type=float, default=1)
p.add_argument("--batch", type=int, default=1)
p.add_argument("--grad_accum", type=int, default=8)
p.add_argument("--lr", type=float, default=2e-5, help="LoRA DPO learning rate (TRL default 1e-6 is for full fine-tuning)")
p.add_argument("--beta", type=float, default=0.1, help="how far the policy may move from the reference")
p.add_argument("--max_length", type=int, default=2048, help="prompt + answer tokens; longer pairs are dropped")
p.add_argument("--out", default="results/dpo-test")
p.add_argument("--four_bit", action="store_true", help="QLoRA, GPU only")
p.add_argument("--resume", action="store_true")
args = p.parse_args()

tok = AutoTokenizer.from_pretrained(args.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# Data. Drop pairs that don't fit instead of truncating them: TRL truncates from the end,
# which would cut off the answers that DPO compares.
ds = load_dataset("json", data_files=args.data, split="train")
if args.n:
    ds = ds.select(range(min(args.n, len(ds))))


def n_tokens(ex):
    msgs = ex["prompt"] + ex["chosen"]
    longest = max(len(c[0]["content"]) for c in (ex["chosen"], ex["rejected"]))
    ids = tok.apply_chat_template(msgs, tokenize=True, return_dict=True)["input_ids"]
    return {"n_tok": len(ids) + longest // 3}  # rough allowance for a longer rejected answer


before = len(ds)
ds = ds.map(n_tokens).filter(lambda ex: ex["n_tok"] <= args.max_length)
ds = ds.remove_columns([c for c in ds.column_names if c not in ("prompt", "chosen", "rejected")])
print(f"{len(ds)} pairs ({before - len(ds)} dropped as longer than {args.max_length} tokens)")

# Model
if args.four_bit:
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant,
                                                 dtype=torch.bfloat16, device_map="auto")
else:
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)

# Same LoRA settings as SFT so the two approaches differ only in the objective
lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                  target_modules="all-linear", task_type="CAUSAL_LM")

config = DPOConfig(
    output_dir=args.out,
    beta=args.beta,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch,
    gradient_accumulation_steps=args.grad_accum,
    learning_rate=args.lr,
    lr_scheduler_type="cosine",
    warmup_steps=10,
    max_length=args.max_length,
    logging_steps=5,
    save_steps=100,
    save_total_limit=2,
    bf16=args.four_bit,
    gradient_checkpointing=args.four_bit,
    report_to="none",
)

trainer = DPOTrainer(model=model, args=config, train_dataset=ds, processing_class=tok, peft_config=lora)
trainer.train(resume_from_checkpoint=args.resume or None)
trainer.save_model(args.out)

# Loss / reward-margin curves for the report (rewards/margins, rewards/accuracies)
with open(f"{args.out}/log_history.json", "w") as f:
    json.dump(trainer.state.log_history, f, indent=1)
print("Saved adapter to", args.out)
