# Prediction script for Flan-T5 (Approach 3).
# Writes the same format as eval/predict.py, so eval/score.py works unchanged.
#
# Laptop:
#   python eval/predict_t5.py --model results/t5-test --n 10 --out results/preds-t5-test.jsonl
# GPU:
#   python3 eval/predict_t5.py --model results/t5-large --n 100 --out results/preds-t5-large.jsonl

import argparse
import json
import torch
from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--model", default="results/t5-test", help="folder of the trained T5 model")
p.add_argument("--n", type=int, default=20, help="number of test examples (0 = all)")
p.add_argument("--out", default="results/preds-t5-test.jsonl")
args = p.parse_args()

# Same 1,000 test examples as the other models, in T5's input format
test = load_dataset("json", data_files="data/t5_test.jsonl", split="train")
if args.n:
    test = test.select(range(args.n))

# The saved tokenizer already includes the added characters ("{", "}", ...)
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device)
model.eval()

with open(args.out, "w", encoding="utf-8") as f:
    for i, ex in enumerate(test):
        inputs = tok(ex["input"], max_length=1024, truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256, do_sample=False)  # greedy, repeatable
        pred = tok.decode(out[0], skip_special_tokens=True)
        f.write(json.dumps({"id": ex["id"], "prediction": pred, "answer": ex["target"]}) + "\n")
        print(f"{i + 1}/{len(test)}")

print("Saved predictions to", args.out)