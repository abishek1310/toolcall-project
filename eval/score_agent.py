# Summarizes agent benchmark runs (files from eval/run_agent_benchmark.py).
#
#   python eval/score_agent.py results/agent-*.jsonl --csv results/agent_table.csv
#
# Per model: task success rate (overall and per category), mean model calls ("steps") and tool
# calls per task, latency per task, cost per task, and reliability counts (invalid outputs,
# argument-validation errors, tool errors, unnecessary calls on no-tool tasks, loops, step limits).

import argparse
import csv
import json
import os
from collections import Counter, defaultdict


def summarize(rows):
    n = len(rows)
    m = {"n_tasks": n, "success_rate": sum(r["success"] for r in rows) / n}
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["success"])
    for c, v in by_cat.items():
        m[f"success_{c}"] = sum(v) / len(v)
    for k in ["model_calls", "tool_calls", "model_latency_s", "wall_s", "cost_usd", "prompt_tokens", "completion_tokens"]:
        m[f"mean_{k}"] = sum(r.get(k, 0) or 0 for r in rows) / n
    for k in ["invalid_outputs", "validation_errors", "tool_errors", "unnecessary_calls", "premature_final"]:
        m[f"total_{k}"] = sum(r.get(k, 0) or 0 for r in rows)
    stops = Counter(r["stop_reason"] for r in rows)
    for s in ["answered", "step_limit", "loop", "invalid_output", "crash"]:
        m[f"stop_{s}"] = stops.get(s, 0)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--csv")
    a = ap.parse_args()

    runs = []
    for p in a.files:
        rows = [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]
        runs.append((os.path.splitext(os.path.basename(p))[0].removeprefix("agent-"), summarize(rows)))

    w = max(len(n) for n, _ in runs) + 2
    cols = [("success_rate", "success", "{:.1%}"), ("mean_model_calls", "steps/task", "{:.2f}"),
            ("mean_tool_calls", "tools/task", "{:.2f}"), ("mean_wall_s", "sec/task", "{:.2f}"),
            ("mean_cost_usd", "USD/task", "{:.5f}"), ("total_invalid_outputs", "invalid", "{:.0f}"),
            ("total_validation_errors", "bad args", "{:.0f}"), ("total_unnecessary_calls", "unneeded", "{:.0f}"),
            ("stop_loop", "loops", "{:.0f}"), ("stop_step_limit", "step lim", "{:.0f}")]
    print("model".ljust(w) + "".join(h.rjust(12) for _, h, _ in cols))
    for name, m in runs:
        print(name.ljust(w) + "".join(fmt.format(m[k]).rjust(12) for k, _, fmt in cols))
    cats = sorted({k for _, m in runs for k in m if k.startswith("success_") and k != "success_rate"})
    print("\nsuccess by category")
    print("model".ljust(w) + "".join(c.removeprefix("success_")[:18].rjust(20) for c in cats))
    for name, m in runs:
        print(name.ljust(w) + "".join((f"{m[c]:.0%}" if c in m else "-").rjust(20) for c in cats))

    if a.csv:
        keys = sorted({k for _, m in runs for k in m})
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=["model"] + keys)
            wr.writeheader()
            for name, m in runs:
                wr.writerow({"model": name, **m})
        print("\nWrote", a.csv)
