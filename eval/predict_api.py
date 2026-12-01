# API baseline (frontier reference model). Same prompt as SFT/DPO (data/common.py:build_prompt),
# same output format as eval/predict.py, plus latency, token usage and cost per example.
#
# Works with any OpenAI-compatible endpoint:
#   OpenAI:  python eval/predict_api.py --model gpt-4o-mini --n 0 --out results/preds-gpt-4o-mini.jsonl
#   Gemini:  python eval/predict_api.py --model gemini-2.5-flash --api_key_env GEMINI_API_KEY \
#              --base_url https://generativelanguage.googleapis.com/v1beta/openai/ --n 0 --out results/preds-gemini.jsonl
#
# Keys go in a git-ignored .env file (see .env.example).  pip install openai python-dotenv
# Pass the provider's current prices (USD per 1M tokens) to get cost: --price_in 0.15 --price_out 0.60
# Re-running with the same --out resumes where it stopped.

import argparse
import json
import os
import sys
import time

from openai import OpenAI

sys.path.append("data")
from common import build_answer, build_prompt

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

p = argparse.ArgumentParser()
p.add_argument("--model", default="gpt-4o-mini")
p.add_argument("--base_url", default=None)
p.add_argument("--api_key_env", default="OPENAI_API_KEY")
p.add_argument("--data", default="data/test.jsonl")
p.add_argument("--n", type=int, default=20, help="number of test examples (0 = all)")
p.add_argument("--out", default="results/preds-api.jsonl")
p.add_argument("--price_in", type=float, default=0.0, help="USD per 1M input tokens")
p.add_argument("--price_out", type=float, default=0.0, help="USD per 1M output tokens")
p.add_argument("--max_tokens", type=int, default=512)
args = p.parse_args()

key = os.environ.get(args.api_key_env)
if not key:
    sys.exit(f"Set {args.api_key_env} in .env first")
client = OpenAI(api_key=key, base_url=args.base_url)

test = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
if args.n:
    test = test[: args.n]
done = set()
if os.path.exists(args.out):
    done = {json.loads(line)["id"] for line in open(args.out, encoding="utf-8") if line.strip()}
print(f"{len(test)} examples, {len(done)} already done")

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "a", encoding="utf-8") as f:
    for i, ex in enumerate(test):
        if ex["id"] in done:
            continue
        for attempt in range(5):
            try:
                t0 = time.perf_counter()
                resp = client.chat.completions.create(
                    model=args.model, messages=build_prompt(ex), temperature=0, max_tokens=args.max_tokens
                )
                latency = time.perf_counter() - t0
                break
            except Exception as e:  # rate limits / transient errors: back off and retry
                wait = 2 ** attempt * 5
                print(f"  error ({type(e).__name__}: {e}); retrying in {wait}s")
                time.sleep(wait)
        else:
            sys.exit("Too many API errors; re-run the same command later to resume")

        pin = resp.usage.prompt_tokens if resp.usage else 0
        pout = resp.usage.completion_tokens if resp.usage else 0
        f.write(json.dumps({
            "id": ex["id"],
            "prediction": resp.choices[0].message.content or "",
            "answer": build_answer(ex),
            "latency_s": round(latency, 4),
            "prompt_tokens": pin,
            "completion_tokens": pout,
            "cost_usd": (pin * args.price_in + pout * args.price_out) / 1e6,
        }) + "\n")
        f.flush()
        print(f"{i + 1}/{len(test)}")

print("Saved predictions to", args.out)
