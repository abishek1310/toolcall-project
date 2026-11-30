from datasets import load_dataset
from common import build_prompt, build_answer


def to_sft(example):
    return {
        "prompt": build_prompt(example),
        "completion": [{"role": "assistant", "content": build_answer(example)}],
    }


for split in ["train", "test"]:
    ds = load_dataset("json", data_files=f"data/{split}.jsonl", split="train")
    ds = ds.map(to_sft, remove_columns=ds.column_names)
    ds.to_json(f"data/sft_{split}.jsonl")
    print(split, len(ds))

print(ds[0])