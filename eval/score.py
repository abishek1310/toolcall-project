# Scoring script: compares predicted tool calls to the correct ones (xLAM test set).
#
#   python eval/score.py results/preds-sft-7b.jsonl
#   python eval/score.py results/preds-*.jsonl --csv results/xlam_table.csv --errors results/errors
#
# Metrics (all out of every example in the file, except "args | tools"):
#   Valid JSON       output parses as a list of {"name", "arguments"} calls
#   Correct tools    the multiset of tool names matches (call order ignored)
#   Args | tools     of the examples with correct tools, % whose arguments all match
#   Exact (strict)   every call identical as JSON  (95 != 95.0, "5" != 5)
#   Exact (norm)     same, but int/float compared by value (95 == 95.0); strings still strict
#
# Each wrong example also gets ONE primary error category (first that applies):
#   invalid_json  bad_format  missed_call  extra_call  wrong_tool
#   missing_arg   extra_arg   wrong_type   wrong_value
# Prediction files may also carry "latency_s", "prompt_tokens", "completion_tokens",
# "cost_usd"; their means/totals are reported when present.

import argparse
import csv
import json
import os
from collections import Counter

ERROR_TYPES = ["invalid_json", "bad_format", "missed_call", "extra_call", "wrong_tool",
               "missing_arg", "extra_arg", "wrong_type", "wrong_value"]


# --------------------------------------------------------------------- parsing
def parse_output(text):
    """Return (calls, error). calls is a list of {"name", "arguments"} dicts, or None."""
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        calls = json.loads(text)
    except json.JSONDecodeError:
        return None, "invalid_json"
    if isinstance(calls, dict):
        calls = [calls]
    if not isinstance(calls, list) or not all(isinstance(c, dict) for c in calls):
        return None, "bad_format"
    return calls, None


def parse_calls(text):
    """Turn the model's text output into a list of tool calls, or None if it isn't valid."""
    return parse_output(text)[0]


# ----------------------------------------------------------------- comparison
def tool_names(calls):
    """Sorted list of tool names, so the order of calls doesn't matter."""
    return sorted(str(c.get("name")) for c in calls)


def canonical(calls):
    """Each call as a sorted-key JSON string, sorted, so order doesn't affect the comparison."""
    return sorted(json.dumps(c, sort_keys=True) for c in calls)


def norm(v):
    """Numbers compared by value (95 == 95.0). bool stays bool (True != 1)."""
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, list):
        return [norm(x) for x in v]
    if isinstance(v, dict):
        return {k: norm(x) for k, x in v.items()}
    return v


def args_of(call):
    a = call.get("arguments", {})
    return a if isinstance(a, dict) else {"__not_a_dict__": a}


def same_call(p, g):
    return str(p.get("name")) == str(g.get("name")) and norm(args_of(p)) == norm(args_of(g))


def pair_calls(pred, gold):
    """Pair each gold call with a predicted call of the same name. Exact matches are
    paired first, then the rest in order. Assumes the name multisets are equal."""
    unused = list(range(len(pred)))
    pairs = [None] * len(gold)
    for gi, g in enumerate(gold):
        for pi in unused:
            if same_call(pred[pi], g):
                pairs[gi] = pi
                unused.remove(pi)
                break
    for gi, g in enumerate(gold):
        if pairs[gi] is None:
            for pi in unused:
                if str(pred[pi].get("name")) == str(g.get("name")):
                    pairs[gi] = pi
                    unused.remove(pi)
                    break
    return [(pred[pi], gold[gi]) for gi, pi in enumerate(pairs)]


def arg_errors(p_args, g_args):
    """Which kinds of argument problems a (pred, gold) pair has."""
    errs = []
    if any(k not in p_args for k in g_args):
        errs.append("missing_arg")
    if any(k not in g_args for k in p_args):
        errs.append("extra_arg")
    for k in g_args:
        if k in p_args and norm(p_args[k]) != norm(g_args[k]):
            pv, gv = norm(p_args[k]), norm(g_args[k])
            errs.append("wrong_type" if type(pv) is not type(gv) else "wrong_value")
    return errs


def classify(pred, gold, parse_error):
    """Primary error category for one example, or None if correct (normalized)."""
    if parse_error:
        return parse_error
    if tool_names(pred) != tool_names(gold):
        if len(pred) < len(gold):
            return "missed_call"
        if len(pred) > len(gold):
            return "extra_call"
        return "wrong_tool"
    found = set()
    for p, g in pair_calls(pred, gold):
        found.update(arg_errors(args_of(p), args_of(g)))
    for e in ["missing_arg", "extra_arg", "wrong_type", "wrong_value"]:
        if e in found:
            return e
    return None


# -------------------------------------------------------------------- scoring
def score_rows(rows):
    """Return (metrics dict, per-example list of (row, category))."""
    c = Counter()
    errors = Counter()
    detailed = []
    lat, ptok, ctok, cost = [], 0, 0, 0.0
    for r in rows:
        pred, perr = parse_output(r["prediction"])
        gold = json.loads(r["answer"])
        cat = classify(pred, gold, perr)
        detailed.append((r, cat))
        if cat:
            errors[cat] += 1
        if pred is not None:
            c["valid"] += 1
            if tool_names(pred) == tool_names(gold):
                c["tools_ok"] += 1
                if cat is None:
                    c["args_ok"] += 1
            if canonical(pred) == canonical(gold):
                c["exact_strict"] += 1
        if cat is None:
            c["exact_norm"] += 1
        if "latency_s" in r:
            lat.append(r["latency_s"])
        ptok += r.get("prompt_tokens", 0) or 0
        ctok += r.get("completion_tokens", 0) or 0
        cost += r.get("cost_usd", 0) or 0

    n = len(rows)
    m = {
        "n": n,
        "valid_json": c["valid"] / n,
        "tool_acc": c["tools_ok"] / n,
        "args_given_tools": c["args_ok"] / c["tools_ok"] if c["tools_ok"] else 0.0,
        "exact_strict": c["exact_strict"] / n,
        "exact_norm": c["exact_norm"] / n,
    }
    for e in ERROR_TYPES:
        m["err_" + e] = errors[e]
    if lat:
        m["mean_latency_s"] = sum(lat) / len(lat)
    if ptok or ctok:
        m["prompt_tokens"], m["completion_tokens"] = ptok, ctok
    if cost:
        m["cost_usd_total"] = cost
        m["cost_usd_per_example"] = cost / n
    return m, detailed


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def model_name(path):
    return os.path.splitext(os.path.basename(path))[0].removeprefix("preds-")


def print_single(m):
    print(f"Examples:        {m['n']}")
    print(f"Valid JSON:      {m['valid_json']:.1%}")
    print(f"Correct tools:   {m['tool_acc']:.1%}")
    print(f"Args | tools:    {m['args_given_tools']:.1%}")
    print(f"Exact (strict):  {m['exact_strict']:.1%}")
    print(f"Exact (norm):    {m['exact_norm']:.1%}")
    if "mean_latency_s" in m:
        print(f"Mean latency:    {m['mean_latency_s']:.2f} s")
    if "cost_usd_total" in m:
        print(f"Cost:            ${m['cost_usd_total']:.4f} total, ${m['cost_usd_per_example']:.6f} / example")
    print("Errors:          " + ", ".join(f"{e}={m['err_' + e]}" for e in ERROR_TYPES if m["err_" + e]))


def print_table(names, metrics):
    cols = ["valid_json", "tool_acc", "args_given_tools", "exact_strict", "exact_norm"]
    w = max(len(x) for x in names) + 2
    print("model".ljust(w) + "".join(c.rjust(18) for c in ["n"] + cols))
    for name, m in zip(names, metrics):
        print(name.ljust(w) + str(m["n"]).rjust(18) + "".join(f"{m[c]:.1%}".rjust(18) for c in cols))
    print("\nerror counts")
    print("model".ljust(w) + "".join(e.rjust(14) for e in ERROR_TYPES))
    for name, m in zip(names, metrics):
        print(name.ljust(w) + "".join(str(m["err_" + e]).rjust(14) for e in ERROR_TYPES))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="prediction .jsonl files from eval/predict*.py")
    ap.add_argument("--csv", help="write one row per model to this CSV")
    ap.add_argument("--errors", help="folder: write each model's wrong examples (with category) as jsonl")
    a = ap.parse_args()

    names, metrics = [], []
    for path in a.files:
        m, detailed = score_rows(load(path))
        names.append(model_name(path))
        metrics.append(m)
        if a.errors:
            os.makedirs(a.errors, exist_ok=True)
            with open(os.path.join(a.errors, f"errors-{names[-1]}.jsonl"), "w", encoding="utf-8") as f:
                for r, cat in detailed:
                    if cat:
                        f.write(json.dumps({"category": cat, **r}) + "\n")

    if len(a.files) == 1:
        print_single(metrics[0])
    else:
        print_table(names, metrics)

    if a.csv:
        keys = sorted({k for m in metrics for k in m})
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=["model"] + keys)
            wr.writeheader()
            for name, m in zip(names, metrics):
                wr.writerow({"model": name, **m})
        print("\nWrote", a.csv)
