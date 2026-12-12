# Error analysis for all models.

import json
import sys

ERROR_TYPES = ["invalid_format", "extra_call", "missed_call", "wrong_tool",
               "missing_arg", "extra_arg", "wrong_type", "wrong_value"]
DPO_TARGETED = {"extra_call", "missed_call", "wrong_tool", "missing_arg", "wrong_value"}


def parse_calls(text):
    """Same rules as eval/score.py: the model's text -> list of calls, or None if invalid."""
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        calls = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(calls, dict):
        calls = [calls]
    if not isinstance(calls, list) or not all(isinstance(c, dict) for c in calls):
        return None
    return calls


def as_text(x):
    """Turn a call or value into text, so two of them can be compared exactly."""
    return json.dumps(x, sort_keys=True)


def count_matches(pred_items, gold_items):
    """How many predicted items also appear in the correct answer (each correct item used once)."""
    remaining = list(gold_items)
    hits = 0
    for item in pred_items:
        if item in remaining:
            remaining.remove(item)
            hits += 1
    return hits


def main_error(pred, gold):
    """Return the main error type of one example, or None if it's exactly right."""
    if pred is None:
        return "invalid_format"
    if sorted(as_text(c) for c in pred) == sorted(as_text(c) for c in gold):
        return None  # exact match

    # Step 1: are the tools right?
    pred_names = sorted(str(c.get("name")) for c in pred)
    gold_names = sorted(str(c.get("name")) for c in gold)
    if pred_names != gold_names:
        if len(pred) > len(gold):
            return "extra_call"
        if len(pred) < len(gold):
            return "missed_call"
        return "wrong_tool"

    # Step 2: tools are right, so compare the arguments of each call (paired by tool name)
    found = set()
    for p, g in zip(sorted(pred, key=lambda c: str(c.get("name"))),
                    sorted(gold, key=lambda c: str(c.get("name")))):
        p_args = p.get("arguments") if isinstance(p.get("arguments"), dict) else {}
        g_args = g.get("arguments") if isinstance(g.get("arguments"), dict) else {}
        for key in g_args:
            if key not in p_args:
                found.add("missing_arg")
            elif as_text(p_args[key]) != as_text(g_args[key]):
                if type(p_args[key]) is not type(g_args[key]):
                    found.add("wrong_type")   # e.g. "5" instead of 5
                else:
                    found.add("wrong_value")  # e.g. 6 instead of 5
        for key in p_args:
            if key not in g_args:
                found.add("extra_arg")

    # If several argument errors, report the first one in the list order
    for e in ERROR_TYPES:
        if e in found:
            return e
    return "wrong_value"  # e.g. same values in a different call order


def prf(hits, n_pred, n_gold):
    """Precision, recall, F1 from counts."""
    p = hits / n_pred if n_pred else 0.0
    r = hits / n_gold if n_gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def analyze(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    valid = exact = 0
    tool_hits = tool_pred = tool_gold = 0
    call_hits = call_pred = call_gold = 0
    errors = {e: 0 for e in ERROR_TYPES}

    for r in rows:
        gold = json.loads(r["answer"])
        pred = parse_calls(r["prediction"])
        calls = pred if pred is not None else []  # invalid output = predicted nothing

        # Tool level: comparing tool names
        tool_hits += count_matches([c.get("name") for c in calls], [c.get("name") for c in gold])
        tool_pred += len(calls)
        tool_gold += len(gold)

        # Call level: comparing full calls (name + all arguments)
        call_hits += count_matches([as_text(c) for c in calls], [as_text(c) for c in gold])
        call_pred += len(calls)
        call_gold += len(gold)

        # Main error of this example
        err = main_error(pred, gold)
        if pred is not None:
            valid += 1
        if err is None:
            exact += 1
        else:
            errors[err] += 1

    n = len(rows)
    return {
        "n": n,
        "valid": valid / n,
        "exact": exact / n,
        "tool": prf(tool_hits, tool_pred, tool_gold),
        "call": prf(call_hits, call_pred, call_gold),
        "errors": {e: errors[e] / n for e in ERROR_TYPES},
    }


#  Run on every file and print two tables 
results = {}
for path in sys.argv[1:]:
    name = path.replace("\\", "/").split("/")[-1].removeprefix("preds-").removesuffix(".jsonl")
    results[name] = analyze(path)
names = list(results)

lines = ["## Metrics\n",
         "| Model | N | Valid JSON | Exact match | Tool-name P / R / F1 (per call) | Full-call P / R / F1 (per call) |",
         "|---|---|---|---|---|---|"]
for m in names:
    r = results[m]
    tool = " / ".join(f"{x:.1%}" for x in r["tool"])
    call = " / ".join(f"{x:.1%}" for x in r["call"])
    lines.append(f"| {m} | {r['n']} | {r['valid']:.1%} | {r['exact']:.1%} | {tool} | {call} |")

lines += ["\n## Main error per example (% of all examples)\n",
          "| Error type | Targeted by DPO? | " + " | ".join(names) + " |",
          "|---|---|" + "---|" * len(names)]
for e in ERROR_TYPES:
    tag = "yes" if e in DPO_TARGETED else "no"
    lines.append(f"| {e} | {tag} | " + " | ".join(f"{results[m]['errors'][e]:.1%}" for m in names) + " |")

report = "\n".join(lines)
print(report)
with open("results/error_analysis.md", "w", encoding="utf-8") as f:
    f.write(report + "\n")
print("\nSaved to results/error_analysis.md")