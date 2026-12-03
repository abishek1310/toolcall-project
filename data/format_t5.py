# Builds the Flan-T5 (Approach 3) dataset: plain input text -> target text.
#   input:  tools + query + instruction
#   target: the correct tool calls as a JSON list (same answer format as SFT/DPO)


import json
from datasets import load_dataset
from transformers import AutoTokenizer
from common import build_answer

MODEL = "google/flan-t5-large"   # same tokenizer for all Flan-T5 sizes
MAX_INPUT = 1024                 # max input tokens (T5 was pre-trained on 512, but can handle more)
MAX_TARGET = 256                 # max target tokens
EXTRA_TOKENS = ["{", "}", "<", "~", "\\", "^", "`"]  # characters missing from T5's vocabulary

tok = AutoTokenizer.from_pretrained(MODEL)
tok.add_tokens(EXTRA_TOKENS)


def build_input(example):
    """Tools (compact JSON, to save tokens) + query + instruction."""
    tools = json.dumps(json.loads(example["tools"]), separators=(",", ":"))
    return f"Tools: {tools}\nQuery: {example['query']}\nAnswer with a JSON list of tool calls."


def survives_tokenizer(target):
    """True if the target can be tokenized and decoded back into the same JSON."""
    decoded = tok.decode(tok(target).input_ids, skip_special_tokens=True)
    try:
        return json.loads(decoded) == json.loads(target)
    except json.JSONDecodeError:
        return False


for split in ["train", "test"]:
    ds = load_dataset("json", data_files=f"data/{split}.jsonl", split="train")
    rows, too_long, bad_chars = [], 0, 0

    for ex in ds:
        inp = build_input(ex)
        tgt = build_answer(ex)

        if split == "train":
            # Skip examples that don't fit
            if len(tok(inp).input_ids) > MAX_INPUT or len(tok(tgt).input_ids) > MAX_TARGET:
                too_long += 1
                continue
            # Skip examples whose answer T5 can't represent
            if not survives_tokenizer(tgt):
                bad_chars += 1
                continue

        rows.append({"id": ex["id"], "input": inp, "target": tgt})

    with open(f"data/t5_{split}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print(f"{split}: kept {len(rows)} of {len(ds)} | too long: {too_long} | unrepresentable characters: {bad_chars}")

print("Example input: ", rows[0]["input"][:300])
print("Example target:", rows[0]["target"])