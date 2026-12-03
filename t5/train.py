# Approach 3: full fine-tuning of Flan-T5 (encoder-decoder), all weights updated.
# Input text (tools + query) -> target text (JSON list of tool calls).

import argparse
import json
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

# Must match data/format_t5.py: characters missing from T5's vocabulary
EXTRA_TOKENS = ["{", "}", "<", "~", "\\", "^", "`"]

# Each new character starts as a copy of a similar existing one (e.g. "{" starts like "(")
SIMILAR = {"{": "(", "}": ")", "<": "(", "~": "-", "\\": "/", "^": "-", "`": "'"}

#  Command-line settings 
p = argparse.ArgumentParser()
p.add_argument("--model", default="google/flan-t5-small")
p.add_argument("--n", type=int, default=50, help="number of training examples (0 = all)")
p.add_argument("--epochs", type=float, default=1)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--accum", type=int, default=8)        # effective batch = batch x accum = 32, same as SFT/DPO
p.add_argument("--lr", type=float, default=3e-4)      # typical for T5 fine-tuning with Adafactor
p.add_argument("--out", default="results/t5-test")
p.add_argument("--bf16", action="store_true", help="bfloat16 + gradient checkpointing (GPU only)")
p.add_argument("--resume", action="store_true", help="resume from last checkpoint")
args = p.parse_args()

#  Data 
ds = load_dataset("json", data_files="data/t5_train.jsonl", split="train")
if args.n:
    ds = ds.select(range(args.n))

#  Tokenizer and model 
tok = AutoTokenizer.from_pretrained(args.model)
tok.add_tokens(EXTRA_TOKENS)
model = AutoModelForSeq2SeqLM.from_pretrained(args.model)

# T5's embedding table already has spare rows (32,128 rows vs. 32,100 tokens), so the new tokens usually fit without resizing. Resize only if needed.
if len(tok) > model.get_input_embeddings().weight.shape[0]:
    model.resize_token_embeddings(len(tok))

#  Initialize the new characters' embeddings 
# Untrained embeddings mean the model can't produce the new characters yet,
# so copy the embeddings of similar existing characters as a starting point.
emb_in = model.get_input_embeddings().weight     # used when reading the character
emb_out = model.get_output_embeddings().weight   # used when writing the character
with torch.no_grad():
    for new_char, old_char in SIMILAR.items():
        new_id = tok.convert_tokens_to_ids(new_char)
        old_id = tok(old_char, add_special_tokens=False).input_ids[-1]
        emb_in[new_id] = emb_in[old_id]
        emb_out[new_id] = emb_out[old_id]


def preprocess(batch):
    """Tokenize inputs and targets; targets become the labels the model learns to produce."""
    enc = tok(batch["input"], max_length=1024, truncation=True)
    enc["labels"] = tok(text_target=batch["target"], max_length=256, truncation=True)["input_ids"]
    return enc


ds = ds.map(preprocess, batched=True, remove_columns=ds.column_names)

# Pads each batch; padded label positions are ignored in the loss
collator = DataCollatorForSeq2Seq(tok, model=model)

#  Training settings 
config = Seq2SeqTrainingArguments(
    output_dir=args.out,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch,
    gradient_accumulation_steps=args.accum,
    learning_rate=args.lr,
    optim="adafactor",              # memory-efficient optimizer, standard for T5
    logging_steps=10,
    save_steps=200,
    save_total_limit=2,
    bf16=args.bf16,                 # bfloat16 is stable for T5 (fp16 is not)
    gradient_checkpointing=args.bf16,
    report_to="none",
)

trainer = Seq2SeqTrainer(
    model=model,
    args=config,
    train_dataset=ds,
    data_collator=collator,
    processing_class=tok,
)

#  Train, save, and record metrics 
result = trainer.train(resume_from_checkpoint=args.resume or None)
trainer.save_model(args.out)          # saves all weights (full fine-tuning, not an adapter)
tok.save_pretrained(args.out)         # saves the tokenizer WITH the added characters
metrics = dict(result.metrics, n_examples=len(ds), steps=trainer.state.global_step)
with open(f"{args.out}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("Saved model and metrics to", args.out)