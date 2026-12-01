# Approach 2 data: builds DPO preference pairs from data/train.jsonl -> data/dpo_train.jsonl
#
# Each pair:  prompt   = system (tools) + user (query)       -- same build_prompt() as SFT/eval
#             chosen   = the correct tool-call JSON
#             rejected = the correct answer, corrupted in ONE way:
#   wrong_tool     swap one call's tool for a different tool from that example's tool list
#   drop_arg       remove one argument (required ones preferred)
#   change_value   change one argument's value (number shifted, string altered, bool flipped, ...)
#   wrong_type     same value, wrong type (5 -> "5", "5" -> 5, [1, 2] -> "[1, 2]")
#   drop_call      multi-call answers: remove one call
#   duplicate_call duplicate one call
# The corruption is picked uniformly among those that apply to the example. With --pairs 2,
# each example gets two pairs with different corruptions.
#
#   python dpo/build_pairs.py                 (writes data/dpo_train.jsonl, prints counts)
#   python dpo/build_pairs.py --pairs 2

import argparse
import copy
import json
import random
import sys
from collections import Counter

sys.path.append("data")
from common import build_answer, build_prompt


def is_required(spec):
    """xLAM marks optional params with 'optional' in the type and/or a default value."""
    if not isinstance(spec, dict):
        return True
    return "optional" not in str(spec.get("type", "")).lower() and spec.get("default") in (None, "")


def change_value(v, rng, spec=None):
    """A different but plausible value of the same type."""
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + rng.choice([-1, 1]) * rng.randint(1, max(2, abs(v) // 2 or 2))
    if isinstance(v, float):
        return round(v * rng.choice([0.5, 1.5, 2.0]) + rng.choice([-1, 1]), 3)
    if isinstance(v, str):
        default = spec.get("default") if isinstance(spec, dict) else None
        if isinstance(default, str) and default and default != v:
            return default  # the tool's default instead of what the user asked for
        words = v.split()
        if len(words) > 1:
            return " ".join(words[: max(1, len(words) // 2)])  # truncated
        return v[::-1] if len(v) > 1 and v[::-1] != v else v + "x"
    if isinstance(v, list) and v:
        out = list(v)
        out.pop(rng.randrange(len(out)))
        return out
    if isinstance(v, dict) and v:
        out = dict(v)
        out.pop(rng.choice(list(out)))
        return out
    return None


def wrong_type(v):
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        try:
            return int(v)
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return [v]
    if isinstance(v, (list, dict)):
        return json.dumps(v)
    return None


def corruptions(calls, tools):
    """Names of the corruptions that apply to this answer."""
    ops = []
    names = {t["name"] for t in tools}
    if calls and len(names) > 1:
        ops.append("wrong_tool")
    if any(c.get("arguments") for c in calls):
        ops += ["drop_arg", "change_value", "wrong_type"]
    if len(calls) > 1:
        ops.append("drop_call")
    if calls:
        ops.append("duplicate_call")
    return ops


def corrupt(calls, tools, op, rng):
    calls = copy.deepcopy(calls)
    specs = {t["name"]: (t.get("parameters") or {}) for t in tools}
    with_args = [i for i, c in enumerate(calls) if c.get("arguments")]

    if op == "wrong_tool":
        i = rng.randrange(len(calls))
        others = [t["name"] for t in tools if t["name"] != calls[i]["name"]]
        calls[i]["name"] = rng.choice(others)
    elif op == "drop_arg":
        i = rng.choice(with_args)
        args = calls[i]["arguments"]
        spec = specs.get(calls[i]["name"], {})
        req = [k for k in args if is_required(spec.get(k))]
        args.pop(rng.choice(req or list(args)))
    elif op in ("change_value", "wrong_type"):
        i = rng.choice(with_args)
        args = calls[i]["arguments"]
        k = rng.choice(list(args))
        spec = specs.get(calls[i]["name"], {}).get(k)
        new = change_value(args[k], rng, spec) if op == "change_value" else wrong_type(args[k])
        if new is None or new == args[k] and type(new) is type(args[k]):
            return None
        args[k] = new
    elif op == "drop_call":
        calls.pop(rng.randrange(len(calls)))
    elif op == "duplicate_call":
        i = rng.randrange(len(calls))
        calls.insert(i + 1, copy.deepcopy(calls[i]))
    return calls


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train.jsonl")
    ap.add_argument("--out", default="data/dpo_train.jsonl")
    ap.add_argument("--pairs", type=int, default=1, help="pairs per training example")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    rows = [json.loads(line) for line in open(a.data, encoding="utf-8") if line.strip()]
    stats = Counter()
    with open(a.out, "w", encoding="utf-8") as f:
        for ex in rows:
            calls = json.loads(ex["answers"])
            tools = json.loads(ex["tools"])
            chosen = build_answer(ex)
            ops = corruptions(calls, tools)
            rng.shuffle(ops)
            made = 0
            for op in ops:
                if made == a.pairs:
                    break
                bad = corrupt(calls, tools, op, rng)
                if bad is None or json.dumps(bad) == chosen:
                    continue
                f.write(json.dumps({
                    "id": ex["id"],
                    "corruption": op,
                    "prompt": build_prompt(ex),
                    "chosen": [{"role": "assistant", "content": chosen}],
                    "rejected": [{"role": "assistant", "content": json.dumps(bad)}],
                }) + "\n")
                stats[op] += 1
                made += 1
            if not made:
                stats["no_pair_possible"] += 1

    print(f"{len(rows)} examples -> {sum(v for k, v in stats.items() if k != 'no_pair_possible')} pairs in {a.out}")
    for k, v in stats.most_common():
        print(f"   {k:16s} {v}")
