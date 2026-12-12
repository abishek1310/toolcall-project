# Scoring script: compares predicted tool calls to the correct ones.
import json
import sys


def parse_calls(text):
    """Turn the model's text output into a list of tool calls, or None if it isn't valid."""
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


def tool_names(calls):
    """Sorted list of tool names, so the order of calls doesn't matter."""
    return sorted(str(c.get("name")) for c in calls)


def canonical(calls):
    """Each call as a sorted-key JSON string, sorted, so order doesn't affect the comparison."""
    return sorted(json.dumps(c, sort_keys=True) for c in calls)


# Loading predictions 
path = sys.argv[1]
rows = [json.loads(line) for line in open(path, encoding="utf-8")]

#  Counting each metric 
valid = tools_ok = exact = 0
for r in rows:
    pred = parse_calls(r["prediction"])
    gold = json.loads(r["answer"])
    if pred is None:
        continue 
    valid += 1
    if tool_names(pred) == tool_names(gold):
        tools_ok += 1  
    if canonical(pred) == canonical(gold):
        exact += 1     
# Report  ("Tool set match" is per example; eval/error_analysis.py reports tool-name F1 per call)
n = len(rows)
print(f"Examples:       {n}")
print(f"Valid JSON:     {valid / n:.1%}")
print(f"Tool set match: {tools_ok / n:.1%}  (all tool names right, per example)")
print(f"Exact match:    {exact / n:.1%}")