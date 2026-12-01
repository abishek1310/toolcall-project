# Prediction script: runs a model on test examples and saves its outputs.
# Works for the base model (no training) or a model with a trained LoRA adapter (SFT or DPO).
#
#   python eval/predict.py --model Qwen/Qwen2.5-7B-Instruct --four_bit --adapter results/sft-r16 --n 0 --batch 8 --out results/preds-sft-r16.jsonl
#
# --batch > 1 generates several examples at once (left padding); much faster on the GPU.
# Re-running with the same --out resumes where it stopped.

import argparse
import json
import os
import sys
import time

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.append("data")
from common import build_prompt, build_answer

# Command-line settings
p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
p.add_argument("--adapter", default=None, help="path to a trained LoRA adapter")
p.add_argument("--n", type=int, default=20, help="number of test examples (0 = all)")
p.add_argument("--out", default="results/preds-base.jsonl")
p.add_argument("--four_bit", action="store_true")
p.add_argument("--data", default="data/test.jsonl", help="test file in xLAM format (e.g. data/bfcl/all.jsonl)")
p.add_argument("--batch", type=int, default=1, help="examples generated at once")
p.add_argument("--max_new_tokens", type=int, default=512)
args = p.parse_args()

# Test data (resume: skip ids already in --out)
test = load_dataset("json", data_files=args.data, split="train")
if args.n:
    test = test.select(range(args.n))
done = set()
if os.path.exists(args.out):
    done = {json.loads(line)["id"] for line in open(args.out, encoding="utf-8") if line.strip()}
todo = [ex for ex in test if ex["id"] not in done]
print(f"{len(test)} examples, {len(done)} already done, {len(todo)} to go")

# Model
tok = AutoTokenizer.from_pretrained(args.model)
tok.padding_side = "left"  # decoder-only models must be padded on the left for batched generation
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
if args.four_bit:
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=quant, dtype=torch.bfloat16, device_map="auto"
    )
else:
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    if torch.cuda.is_available():
        model = model.to("cuda")

# If an adapter is given, attach the trained LoRA weights on top of the base model
if args.adapter:
    model = PeftModel.from_pretrained(model, args.adapter)
model.eval()  # evaluation mode (turns off dropout)

# Generate predictions
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "a", encoding="utf-8") as f:
    for start in range(0, len(todo), args.batch):
        batch = todo[start : start + args.batch]
        # Build the same prompt used in training, as text, then tokenize the batch together
        texts = [tok.apply_chat_template(build_prompt(ex), add_generation_prompt=True, tokenize=False) for ex in batch]
        inputs = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)

        t0 = time.perf_counter()
        with torch.no_grad():  # do_sample=False = always pick the most likely token
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        per_ex = (time.perf_counter() - t0) / len(batch)

        # Keep only the newly generated tokens and convert to text
        new = out[:, inputs["input_ids"].shape[1]:]
        for ex, ids in zip(batch, new):
            pred = tok.decode(ids, skip_special_tokens=True)
            # Save the model's prediction next to the correct answer
            f.write(json.dumps({"id": ex["id"], "prediction": pred, "answer": build_answer(ex),
                                "latency_s": round(per_ex, 4)}) + "\n")
        f.flush()
        print(f"{len(done) + start + len(batch)}/{len(test)}")

print("Saved predictions to", args.out)
