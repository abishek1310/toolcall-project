# Downloads BFCL v3 (Berkeley Function Calling Leaderboard) single-turn Python categories and
# converts them to our xLAM format, so every model is prompted exactly as in training:
#   data/bfcl/<category>.jsonl   and   data/bfcl/all.jsonl   (fields: id, query, tools, answers)
#   data/bfcl/raw/...            original BFCL files (eval/score_bfcl.py reads the possible answers here)
#
#   python eval/bfcl_prepare.py                                  # simple multiple parallel parallel_multiple irrelevance
#   python eval/bfcl_prepare.py --categories simple multiple     # the short version
#
# Tool conversion: BFCL JSON-schema params -> xLAM style {name: {description, type, default}},
# with types written as in xLAM ("str", "int", "float", "bool", "List[str]", "Dict", ...) and
# optional params marked "<type>, optional".
# "answers" holds ONE valid answer (first acceptable value of each param) so eval/predict*.py run
# unchanged; scoring must use eval/score_bfcl.py, which accepts every value BFCL allows.
# irrelevance examples have answers "[]" (the right behaviour is to call no tool).

import argparse
import json
import os
import urllib.request

BASE = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/"
TYPE_MAP = {"string": "str", "integer": "int", "float": "float", "number": "float", "boolean": "bool",
            "array": "List", "tuple": "Tuple", "dict": "Dict", "object": "Dict", "any": "Any"}


def fetch(rel, raw_dir):
    path = os.path.join(raw_dir, rel)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("downloading", rel)
        urllib.request.urlretrieve(BASE + rel, path)
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def xlam_type(spec):
    t = TYPE_MAP.get(spec.get("type", "any"), spec.get("type", "Any"))
    if t in ("List", "Tuple") and "items" in spec:
        t += f"[{xlam_type(spec['items'])}]"
    return t


def to_xlam_tool(fn):
    params = fn.get("parameters", {}) or {}
    required = set(params.get("required", []))
    out = {}
    for name, spec in (params.get("properties") or {}).items():
        desc = spec.get("description", "")
        if "enum" in spec:
            desc += f" One of: {spec['enum']}."
        if spec.get("properties"):  # nested dict: list its fields in the description
            fields = {k: f"{xlam_type(v)}: {v.get('description', '')}" for k, v in spec["properties"].items()}
            desc += f" Fields: {json.dumps(fields)}"
        t = xlam_type(spec) + ("" if name in required else ", optional")
        entry = {"description": desc.strip(), "type": t}
        if "default" in spec:
            entry["default"] = spec["default"]
        out[name] = entry
    return {"name": fn["name"], "description": fn.get("description", ""), "parameters": out}


def unwrap(v):
    """BFCL nests options inside dict values: {key: [options]} (also inside lists of dicts)."""
    if isinstance(v, dict):
        return {k: first_value(o) for k, o in v.items() if o and o[0] != ""}
    if isinstance(v, list):
        return [unwrap(x) for x in v]
    return v


def first_value(options):
    """First acceptable non-empty value of a parameter ("" means 'may be omitted')."""
    return unwrap(next(o for o in options if o != ""))


def one_answer(ground_truth, functions):
    """Optional params whose first option is "" are left out; required ones always included."""
    required = {fn["name"]: set((fn.get("parameters") or {}).get("required", [])) for fn in functions}
    calls = []
    for call in ground_truth:
        (name, args), = call.items()
        keep = {k: o for k, o in args.items()
                if any(x != "" for x in o) and (o[0] != "" or k in required.get(name, ()))}
        calls.append({"name": name, "arguments": {k: first_value(o) for k, o in keep.items()}})
    return calls


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+",
                    default=["simple", "multiple", "parallel", "parallel_multiple", "irrelevance"])
    ap.add_argument("--out_dir", default="data/bfcl")
    a = ap.parse_args()
    raw = os.path.join(a.out_dir, "raw")

    all_rows = []
    for cat in a.categories:
        questions = fetch(f"BFCL_v3_{cat}.json", raw)
        answers = {} if cat == "irrelevance" else {r["id"]: r["ground_truth"] for r in fetch(f"possible_answer/BFCL_v3_{cat}.json", raw)}
        rows = []
        for q in questions:
            turn = q["question"][0]  # single-turn categories only
            query = "\n".join(m["content"] for m in turn if m["role"] == "user")
            gold = [] if cat == "irrelevance" else one_answer(answers[q["id"]], q["function"])
            rows.append({"id": q["id"], "query": query,
                         "tools": json.dumps([to_xlam_tool(fn) for fn in q["function"]]),
                         "answers": json.dumps(gold)})
        with open(os.path.join(a.out_dir, f"{cat}.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        all_rows += rows
        print(f"{cat:18s} {len(rows)}")

    with open(os.path.join(a.out_dir, "all.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in all_rows)
    print(f"{'all':18s} {len(all_rows)}  -> {a.out_dir}/all.jsonl")
    print("Example:", json.dumps(all_rows[0])[:400])
