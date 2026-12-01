# Scores predictions on BFCL v3 data made by eval/bfcl_prepare.py, using BFCL's AST-matching
# rules (our re-implementation of the official ast_checker, single-turn Python categories):
#   - function name must match; no unexpected parameters; all required parameters present
#   - each value must be one of BFCL's acceptable values; an optional parameter may be left
#     out only if "" is among its acceptable values
#   - types checked against the function doc (int is accepted for float, tuple = list)
#   - strings compared after BFCL's standardization: lower-case, drop spaces and , . / - _ * ^
#   - parallel categories: calls may come in any order
#   - irrelevance: correct if the model makes no call (empty list or no parsable call list)
# The official leaderboard (pip install bfcl-eval) uses the same rules; say "BFCL v3 AST
# categories, scored with our re-implementation of the BFCL checker" in the report.
#
#   python eval/score_bfcl.py results/bfcl-sft-7b.jsonl
#   python eval/score_bfcl.py results/bfcl-*.jsonl --csv results/bfcl_table.csv --errors results/errors

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from score import load, model_name, parse_output

PY_TYPES = {"string": (str,), "integer": (int,), "float": (float, int), "number": (float, int),
            "boolean": (bool,), "array": (list,), "tuple": (list, tuple), "dict": (dict,), "object": (dict,)}


def standardize(s):
    return re.sub(r"[ ,./\-_*^]", "", s).lower().replace("'", '"')


def type_ok(v, ptype):
    if ptype not in PY_TYPES:  # "any" or unknown
        return True
    if isinstance(v, bool) and ptype != "boolean":
        return False
    return isinstance(v, PY_TYPES[ptype])


def value_eq(v, o):
    """One predicted value vs one acceptable value."""
    if isinstance(o, dict):
        return isinstance(v, dict) and dict_ok(v, o)
    if isinstance(o, (list, tuple)):
        return isinstance(v, (list, tuple)) and len(v) == len(o) and all(value_eq(a, b) for a, b in zip(v, o))
    if isinstance(o, str):
        return isinstance(v, str) and standardize(v) == standardize(o)
    if isinstance(o, bool) or isinstance(v, bool):
        return v is o
    if isinstance(o, (int, float)):
        return isinstance(v, (int, float)) and float(v) == float(o)
    return v == o


def dict_ok(v, spec):
    """spec = {key: [acceptable values]} (BFCL format for dict-valued params)."""
    for k, x in v.items():
        if k not in spec or not any(value_eq(x, o) for o in spec[k] if o != ""):
            return False
    return all(k in v for k, opts in spec.items() if "" not in opts)


def check_call(pred, gold, fn_doc):
    """Return None if the predicted call is acceptable, else a short error reason."""
    (gname, gargs), = gold.items()
    if str(pred.get("name")) != gname:
        return "wrong_tool"
    args = pred.get("arguments", {})
    if not isinstance(args, dict):
        return "bad_format"
    props = (fn_doc.get("parameters") or {}).get("properties", {})
    required = (fn_doc.get("parameters") or {}).get("required", [])
    for k in args:
        if k not in gargs:
            return "unexpected_param"
    for k in required:
        if k not in args:
            return "missing_required"
    for k, opts in gargs.items():
        if k not in args:
            if "" not in opts:
                return "missing_required"
            continue
        if not type_ok(args[k], props.get(k, {}).get("type", "any")):
            return "wrong_type"
        if not any(value_eq(args[k], o) for o in opts if o != ""):
            return "wrong_value"
    return None


def match_all(preds, golds, docs):
    """Order-free one-to-one matching (backtracking; lists are short). Returns error or None."""
    if len(preds) != len(golds):
        return "wrong_call_count"
    first_err = []

    def solve(gi, used):
        if gi == len(golds):
            return True
        for pi in range(len(preds)):
            if pi in used:
                continue
            gname = next(iter(golds[gi]))
            err = check_call(preds[pi], golds[gi], docs.get(gname, {}))
            if err is None and solve(gi + 1, used | {pi}):
                return True
            if err:
                first_err.append(err)
        return False

    if solve(0, frozenset()):
        return None
    return Counter(first_err).most_common(1)[0][0] if first_err else "wrong_value"


def load_reference(raw_dir, categories):
    """{id: (category, ground_truth or None, {fn_name: fn_doc})}"""
    ref = {}
    for cat in categories:
        qpath = os.path.join(raw_dir, f"BFCL_v3_{cat}.json")
        if not os.path.exists(qpath):
            sys.exit(f"{qpath} missing: run python eval/bfcl_prepare.py first")
        gts = {}
        if cat != "irrelevance":
            gts = {r["id"]: r["ground_truth"] for r in load(os.path.join(raw_dir, "possible_answer", f"BFCL_v3_{cat}.json"))}
        for q in load(qpath):
            ref[q["id"]] = (cat, gts.get(q["id"]), {fn["name"]: fn for fn in q["function"]})
    return ref


def category_of(example_id):
    return re.sub(r"_\d+$", "", str(example_id))


def score_rows(rows, ref):
    per_cat = defaultdict(Counter)
    detailed = []
    for r in rows:
        cat, gt, docs = ref[r["id"]]
        calls, perr = parse_output(r["prediction"])
        if cat == "irrelevance":
            err = None if not calls else "called_irrelevant_tool"
        elif perr:
            err = perr
        else:
            err = match_all(calls, gt, docs)
        per_cat[cat]["n"] += 1
        per_cat[cat]["ok"] += err is None
        if err:
            per_cat[cat]["err_" + err] += 1
        detailed.append((r, cat, err))
    m = {f"{cat}_acc": c["ok"] / c["n"] for cat, c in per_cat.items()}
    m["n"] = sum(c["n"] for c in per_cat.values())
    m["mean_category_acc"] = sum(m[f"{c}_acc"] for c in per_cat) / len(per_cat)
    errs = Counter()
    for c in per_cat.values():
        errs.update({k: v for k, v in c.items() if k.startswith("err_")})
    m.update(errs)
    return m, detailed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--raw_dir", default="data/bfcl/raw")
    ap.add_argument("--csv")
    ap.add_argument("--errors", help="folder for each model's wrong BFCL examples")
    a = ap.parse_args()

    runs = []
    for path in a.files:
        rows = load(path)
        ref = load_reference(a.raw_dir, sorted({category_of(r["id"]) for r in rows}))
        m, detailed = score_rows(rows, ref)
        runs.append((model_name(path), m))
        if a.errors:
            os.makedirs(a.errors, exist_ok=True)
            with open(os.path.join(a.errors, f"errors-{model_name(path)}.jsonl"), "w", encoding="utf-8") as f:
                for r, cat, err in detailed:
                    if err:
                        f.write(json.dumps({"category": cat, "error": err, **r}) + "\n")

    cats = sorted({k[:-4] for _, m in runs for k in m if k.endswith("_acc") and k != "mean_category_acc"})
    cols = [c + "_acc" for c in cats] + ["mean_category_acc"]
    w = max(len(n) for n, _ in runs) + 2
    print("model".ljust(w) + "n".rjust(6) + "".join(c.removesuffix("_acc").rjust(20) for c in cols))
    for name, m in runs:
        print(name.ljust(w) + str(m["n"]).rjust(6) + "".join(
            (f"{m[c]:.1%}" if c in m else "-").rjust(20) for c in cols))
    err_keys = sorted({k for _, m in runs for k in m if k.startswith("err_")})
    print("\nerror counts")
    for name, m in runs:
        print(name.ljust(w) + ", ".join(f"{k[4:]}={m[k]}" for k in err_keys if m.get(k)))

    if a.csv:
        keys = sorted({k for _, m in runs for k in m})
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=["model"] + keys)
            wr.writeheader()
            for name, m in runs:
                wr.writerow({"model": name, **m})
        print("\nWrote", a.csv)
