# Approach 3: full fine-tuning of Flan-T5 (all weights updated, no LoRA).
# Input: tools + query text (data/t5_train.jsonl from data/format_t5.py). Target: tool-call JSON.
#
# Laptop smoke test:  python t5/train.py --model google/flan-t5-small --n 200 --out results/t5-small-test
# L4 real run:        python t5/train.py --model google/flan-t5-large --n 0 --bf16 --gc --batch 4 --grad_accum 8 --out results/t5-large
# Resume after a Spot VM interruption: same command + --resume
#
# Notes
# - T5's vocabulary has no "{" or "}" (and a few other characters), so we add them as new tokens
#   (data/common.py:T5_EXTRA_TOKENS); they use spare embedding rows. The tokenizer is saved with
#   the model so eval/predict_t5.py decodes the same tokens.
# - Use --bf16 on the L4, never fp16: T5 activations overflow in fp16 and the loss becomes NaN.

import argparse
import json
import sys

import torch
from datasets import load_dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)

sys.path.append("data")
from common import T5_EXTRA_TOKENS

p = argparse.ArgumentParser()
p.add_argument("--model", default="google/flan-t5-small")
p.add_argument("--data", default="data/t5_train.jsonl")
p.add_argument("--n", type=int, default=200, help="number of training examples (0 = all)")
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--grad_accum", type=int, default=8)
p.add_argument("--lr", type=float, default=3e-4, help="AdamW peak learning rate (3e-4 works for small; try 1e-4 if large diverges)")
p.add_argument("--max_input", type=int, default=1024)
p.add_argument("--max_target", type=int, default=512)
p.add_argument("--bf16", action="store_true", help="bfloat16 mixed precision (GPU)")
p.add_argument("--gc", action="store_true", help="gradient checkpointing (saves GPU memory)")
p.add_argument("--save_steps", type=int, default=200)
p.add_argument("--out", default="results/t5-test")
p.add_argument("--resume", action="store_true")
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

# Tokenizer + model, with the missing JSON characters added as tokens
tok = AutoTokenizer.from_pretrained(args.model)
added = tok.add_tokens([t for t in T5_EXTRA_TOKENS if t not in tok.get_vocab()])
model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=torch.float32)
# Flan-T5's embedding matrix has 32128 rows but the tokenizer only uses 32100, so the new
# tokens (ids 32100+) already have rows and NO resize is needed. Don't resize anyway: in
# transformers 5, resize_token_embeddings re-ties Flan-T5's separate output layer to the input
# embeddings and wrecks the model (loss 1.3 -> ~1300).
if len(tok) > model.get_input_embeddings().weight.shape[0]:
    model.resize_token_embeddings(len(tok))
print(f"added {added} tokens; vocab {len(tok)}, embedding rows {model.get_input_embeddings().weight.shape[0]}")
if args.gc:
    model.config.use_cache = False  # required with gradient checkpointing

# Data
ds = load_dataset("json", data_files=args.data, split="train")
if args.n:
    ds = ds.select(range(min(args.n, len(ds))))


def tokenize(batch):
    enc = tok(batch["input"], max_length=args.max_input, truncation=True)
    enc["labels"] = tok(text_target=batch["target"], max_length=args.max_target, truncation=True)["input_ids"]
    return enc


ds = ds.map(tokenize, batched=True, remove_columns=ds.column_names)
print(f"{len(ds)} training examples")

# The collator pads each batch and sets padded label positions to -100 (ignored by the loss)
collator = DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100)

steps_per_epoch = max(1, len(ds) // (args.batch * args.grad_accum))
config = Seq2SeqTrainingArguments(
    output_dir=args.out,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch,
    gradient_accumulation_steps=args.grad_accum,
    learning_rate=args.lr,
    lr_scheduler_type="linear",
    warmup_steps=max(1, int(0.03 * steps_per_epoch * args.epochs)),
    weight_decay=0.01,
    max_grad_norm=1.0,
    bf16=args.bf16,
    gradient_checkpointing=args.gc,
    logging_steps=10,
    save_steps=args.save_steps,
    save_total_limit=2,
    report_to="none",
    seed=args.seed,
)

trainer = Seq2SeqTrainer(model=model, args=config, train_dataset=ds,
                         data_collator=collator, processing_class=tok)
trainer.train(resume_from_checkpoint=args.resume or None)
trainer.save_model(args.out)
tok.save_pretrained(args.out)

# Save the loss curve for the report
with open(f"{args.out}/log_history.json", "w") as f:
    json.dump(trainer.state.log_history, f, indent=1)
print("Saved model to", args.out)
