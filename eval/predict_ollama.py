# Prediction script for a larger open model served locally by Ollama.
# Uses the exact same prompt as predict.py and writes the same output format,
# so eval/score.py and eval/error_analysis.py work on its results unchanged.
# Also records the time each example takes (used for the latency comparison).
#
# Usage:
#   ollama pull qwen2.5:14b
#   python eval/predict_ollama.py --model qwen2.5:14b --n 500 --out results/preds-qwen14b-500.jsonl
#
# Safe to stop and restart: examples already in the output file are skipped.

import argparse
import json
import os
import sys
import time

import requests

sys.path.append("data")
from common import build_prompt, build_answer

p = argparse.ArgumentParser()
p.add_argument("--model", default="qwen2.5:14b")
p.add_argument("--n", type=int, default=500, help="number of test examples (0 = all)")
p.add_argument("--out", default="results/preds-qwen14b-500.jsonl")
p.add_argument("--host", default="http://localhost:11434")
args = p.parse_args()

# Same test examples, in the same order, as the other models
if not os.path.exists("data/test.jsonl"):
    sys.exit("data/test.jsonl not found. Run `python data/prepare.py` first (needs Hugging Face login).")
test = [json.loads(line) for line in open("data/test.jsonl", encoding="utf-8")]
if args.n:
    test = test[: args.n]

# Resume: skip examples that are already saved
done = set()
if os.path.exists(args.out):
    done = {json.loads(line)["id"] for line in open(args.out, encoding="utf-8") if line.strip()}
    print(f"Resuming: {len(done)} examples already done")

with open(args.out, "a", encoding="utf-8") as f:
    for i, ex in enumerate(test):
        if ex["id"] in done:
            continue
        start = time.time()
        resp = requests.post(
            f"{args.host}/api/chat",
            json={
                "model": args.model,
                "messages": build_prompt(ex),
                "stream": False,
                # Greedy decoding, same as predict.py (do_sample=False, max_new_tokens=256)
                "options": {"temperature": 0, "num_predict": 256, "seed": 0},
            },
            timeout=600,
        )
        resp.raise_for_status()
        pred = resp.json()["message"]["content"]
        seconds = time.time() - start

        f.write(json.dumps({"id": ex["id"], "prediction": pred, "answer": build_answer(ex),
                            "seconds": round(seconds, 2)}) + "\n")
        f.flush()
        print(f"{i + 1}/{len(test)}  {seconds:.1f}s")

print("Saved predictions to", args.out)
