# Prediction script for Flan-T5 (Approach 3). Writes the same format as eval/predict.py
# ({"id", "prediction", "answer", "latency_s"} per line), so eval/score.py and
# eval/score_bfcl.py work unchanged.
#
#   python eval/predict_t5.py --model results/t5-large --n 0 --out results/preds-t5-large.jsonl
#   python eval/predict_t5.py --model results/t5-large --data data/bfcl/all.jsonl --n 0 --out results/bfcl-t5-large.jsonl
#
# --data is the raw xLAM-format test file (not t5_test.jsonl): the input text is rebuilt
# with data/common.py:fit_t5_input, exactly as data/format_t5.py does for training.
# Re-running with the same --out resumes where it stopped.

import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.append("data")
from common import T5_EXTRA_TOKENS, build_answer, fit_t5_input

p = argparse.ArgumentParser()
p.add_argument("--model", default="google/flan-t5-small", help="fine-tuned checkpoint folder or hub id")
p.add_argument("--data", default="data/test.jsonl")
p.add_argument("--n", type=int, default=20, help="number of test examples (0 = all)")
p.add_argument("--out", default="results/preds-t5.jsonl")
p.add_argument("--batch", type=int, default=8)
p.add_argument("--max_input", type=int, default=1024)
p.add_argument("--max_new_tokens", type=int, default=256)
p.add_argument("--bf16", action="store_true", help="bfloat16 weights (GPU). Never use fp16 with T5: it overflows.")
args = p.parse_args()

# Test data (resume: skip ids already in --out)
test = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
if args.n:
    test = test[: args.n]
done = set()
if os.path.exists(args.out):
    done = {json.loads(line)["id"] for line in open(args.out, encoding="utf-8") if line.strip()}
todo = [ex for ex in test if ex["id"] not in done]
print(f"{len(test)} examples, {len(done)} already done, {len(todo)} to go")

# Model
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(args.model)
missing = [t for t in T5_EXTRA_TOKENS if t not in tok.get_vocab()]
if missing:
    print(f"WARNING: tokenizer has no tokens for {missing}; it cannot output '{{' or '}}', so JSON "
          "will be invalid. Expected for the untrained base model; a fine-tuned checkpoint should "
          "have them (tok.add_tokens + resize_token_embeddings, then save the tokenizer).")
dtype = torch.bfloat16 if args.bf16 else torch.float32
model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=dtype).to(device)
model.eval()

# Generate
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
overflow = 0
with open(args.out, "a", encoding="utf-8") as f:
    for start in range(0, len(todo), args.batch):
        batch = todo[start : start + args.batch]
        texts = []
        for ex in batch:
            text, n, limit, fits = fit_t5_input(ex, tok, args.max_input)
            overflow += not fits
            texts.append(text)
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=args.max_input).to(device)

        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
        if device == "cuda":
            torch.cuda.synchronize()
        per_ex = (time.perf_counter() - t0) / len(batch)

        for ex, ids in zip(batch, out):
            pred = tok.decode(ids, skip_special_tokens=True)
            f.write(json.dumps({"id": ex["id"], "prediction": pred, "answer": build_answer(ex),
                                "latency_s": round(per_ex, 4)}) + "\n")
        f.flush()
        print(f"{len(done) + start + len(batch)}/{len(test)}")

print(f"Saved predictions to {args.out}  ({overflow} inputs were longer than {args.max_input} tokens and truncated)")
