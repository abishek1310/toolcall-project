# Builds DPO preference pairs: for each query, a "chosen" (correct) tool call
# and a "rejected" (corrupted) tool call. DPO trains the model to prefer chosen over rejected.

import json
import random
from collections import Counter
from datasets import load_dataset
from common import build_prompt, build_answer

random.seed(42)  # same corruptions every run, for reproducibility


def change_value(v):
    """Return a different value of the same kind."""
    if isinstance(v, bool):
        return not v
    if isinstance(v, (int, float)):
        return v + 1
    if isinstance(v, str):
        return v + "_wrong" if v else "wrong"
    return None


def corrupt(calls, tools):
    """Make one realistic mistake in a correct list of tool calls."""
    calls = json.loads(json.dumps(calls))  # deep copy, so the original stays unchanged
    used = {c["name"] for c in calls}
    other_tools = [t["name"] for t in tools if t["name"] not in used]
    with_args = [c for c in calls if c.get("arguments")]

    # Pick which kinds of mistakes are possible for this example
    options = ["duplicate_call"]
    if other_tools:
        options.append("wrong_tool")
    if with_args:
        options += ["drop_arg", "change_value"]
    if len(calls) > 1:
        options.append("drop_call")
    kind = random.choice(options)

    if kind == "wrong_tool":          # call a different (distractor) tool
        random.choice(calls)["name"] = random.choice(other_tools)
    elif kind == "drop_arg":          # leave out an argument
        c = random.choice(with_args)
        del c["arguments"][random.choice(list(c["arguments"]))]
    elif kind == "change_value":      # give an argument a wrong value
        c = random.choice(with_args)
        key = random.choice(list(c["arguments"]))
        c["arguments"][key] = change_value(c["arguments"][key])
    elif kind == "drop_call":         # miss one of several required calls
        calls.pop(random.randrange(len(calls)))
    else:                             # make an extra, unnecessary call
        calls.append(json.loads(json.dumps(random.choice(calls))))
    return calls, kind


ds = load_dataset("json", data_files="data/train.jsonl", split="train")
kinds = Counter()


def to_dpo(example):
    rejected, kind = corrupt(json.loads(example["answers"]), json.loads(example["tools"]))
    kinds[kind] += 1
    return {
        "prompt": build_prompt(example),
        "chosen": [{"role": "assistant", "content": build_answer(example)}],
        "rejected": [{"role": "assistant", "content": json.dumps(rejected)}],
    }


ds = ds.map(to_dpo, remove_columns=ds.column_names)
ds.to_json("data/dpo_train.jsonl")

print(len(ds), "pairs")
print("Mistake types:", dict(kinds))
print("Chosen:  ", ds[0]["chosen"][0]["content"])
print("Rejected:", ds[0]["rejected"][0]["content"])