# Builds the Flan-T5 (Approach 3) data files from data/train.jsonl and data/test.jsonl:
#   data/t5_train.jsonl, data/t5_test.jsonl   with fields  id, input, target, n_input_tokens
#
# Overflow handling (inputs longer than --max_input tokens):
#   1. shorten tool/parameter descriptions step by step (data/common.py: T5_DESC_LIMITS)
#   2. still too long:  train -> skipped (and counted)
#                       test  -> kept, so every approach is scored on the same 1,000
#                                examples (the encoder truncates the input at predict time)
#
# Usage:  python data/format_t5.py            (run from the repo root)

import argparse
import json
from collections import Counter

from transformers import AutoTokenizer

from common import T5_EXTRA_TOKENS, build_answer, fit_t5_input

p = argparse.ArgumentParser()
p.add_argument("--tokenizer", default="google/flan-t5-large", help="all Flan-T5 sizes share one tokenizer")
p.add_argument("--max_input", type=int, default=1024)
p.add_argument("--max_target", type=int, default=512)
p.add_argument("--data_dir", default="data")
args = p.parse_args()

tok = AutoTokenizer.from_pretrained(args.tokenizer)
tok.add_tokens(T5_EXTRA_TOKENS)  # count tokens the way the trained model will see them

for split in ["train", "test"]:
    stats = Counter()
    lengths = []
    rows = [json.loads(line) for line in open(f"{args.data_dir}/{split}.jsonl", encoding="utf-8")]
    with open(f"{args.data_dir}/t5_{split}.jsonl", "w", encoding="utf-8") as f:
        for ex in rows:
            text, n, limit, fits = fit_t5_input(ex, tok, args.max_input)
            target = build_answer(ex)
            n_target = len(tok(target).input_ids)

            if limit is not None:
                stats["descriptions_shortened"] += 1
            if not fits:
                stats["too_long_after_shortening"] += 1
                if split == "train":
                    stats["skipped"] += 1
                    continue
            if n_target > args.max_target:
                stats["target_too_long"] += 1
                if split == "train":
                    stats["skipped"] += 1
                    continue

            lengths.append(n)
            f.write(json.dumps({"id": ex["id"], "input": text, "target": target, "n_input_tokens": n}) + "\n")
            stats["written"] += 1

    lengths.sort()
    pct = lambda q: lengths[min(len(lengths) - 1, int(q * len(lengths)))] if lengths else 0
    print(f"== {split}: {len(rows)} examples")
    for k in ["written", "descriptions_shortened", "too_long_after_shortening", "target_too_long", "skipped"]:
        print(f"   {k:28s} {stats[k]}")
    print(f"   input tokens  median {pct(0.5)}  p90 {pct(0.9)}  p99 {pct(0.99)}  max {lengths[-1] if lengths else 0}")
