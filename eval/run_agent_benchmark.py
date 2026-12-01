# Runs the LangGraph agent on the custom multi-step benchmark (eval/agent_tasks.jsonl) with one
# model backend, and writes one result line per task. Summarize several runs with eval/score_agent.py.
#
#   python eval/run_agent_benchmark.py --backend qwen --model Qwen/Qwen2.5-7B-Instruct --four_bit --out results/agent-base-7b.jsonl
#   python eval/run_agent_benchmark.py --backend qwen --model Qwen/Qwen2.5-7B-Instruct --four_bit --adapter results/sft-r16 --out results/agent-sft-r16.jsonl
#   python eval/run_agent_benchmark.py --backend t5 --model results/t5-large --bf16 --out results/agent-t5-large.jsonl
#   python eval/run_agent_benchmark.py --backend api --model gpt-4o-mini --price_in <USD/1M> --price_out <USD/1M> --out results/agent-gpt-4o-mini.jsonl
# Re-running with the same --out skips tasks already done.

import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "agent"))
from backends import add_backend_args, make_backend  # noqa: E402
from graph import build_agent, run_task  # noqa: E402


def numbers_in(text):
    text = re.sub(r"(?<=\d),(?=\d{3})", "", str(text))  # 1,229 -> 1229
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]


def check(answer, spec):
    if answer is None or str(answer).strip() == "":
        return False
    a = str(answer)
    t = spec["type"]
    if t == "number":
        return any(abs(x - spec["value"]) <= spec["tol"] + 1e-9 for x in numbers_in(a))
    if t == "contains":
        return any(s.lower() in a.lower() for s in spec["any"])
    if t == "regex":
        return re.search(spec["pattern"], a) is not None
    if t == "answered":
        return True
    raise ValueError(t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    add_backend_args(ap)
    ap.add_argument("--tasks", default=os.path.join(HERE, "agent_tasks.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_steps", type=int, default=8)
    ap.add_argument("--max_retries", type=int, default=2)
    ap.add_argument("--n", type=int, default=0, help="first n tasks only (0 = all)")
    a = ap.parse_args()

    tasks = [json.loads(line) for line in open(a.tasks, encoding="utf-8") if line.strip()]
    if a.n:
        tasks = tasks[: a.n]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(line)["id"] for line in open(a.out, encoding="utf-8") if line.strip()}

    agent = build_agent(make_backend(a), max_steps=a.max_steps, max_retries=a.max_retries)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a", encoding="utf-8") as f:
        for i, t in enumerate(tasks, 1):
            if t["id"] in done:
                continue
            t0 = time.perf_counter()
            try:
                s = run_task(agent, t["task"], a.max_steps)
                crash = None
            except Exception as e:  # keep the benchmark going; record the crash
                s, crash = {"stats": {}, "history": [], "trace": [], "steps": 0}, f"{type(e).__name__}: {e}"
            wall = time.perf_counter() - t0
            st = s.get("stats", {})
            ok = check(s.get("final_answer"), t["check"])
            row = {
                "id": t["id"], "category": t["category"], "needs_tools": t["needs_tools"],
                "success": ok, "final_answer": s.get("final_answer"),
                "stop_reason": crash and "crash" or s.get("stop_reason"),
                "model_calls": s.get("steps", 0), "tool_calls": st.get("tool_calls", 0),
                "tools_used": st.get("tools_used", []),
                "unnecessary_calls": st.get("tool_calls", 0) if not t["needs_tools"] else 0,
                "invalid_outputs": st.get("invalid_outputs", 0),
                "validation_errors": st.get("validation_errors", 0),
                "tool_errors": st.get("tool_errors", 0), "premature_final": st.get("premature_final", 0),
                "model_latency_s": round(st.get("latency_s", 0), 3), "wall_s": round(wall, 3),
                "prompt_tokens": st.get("prompt_tokens", 0), "completion_tokens": st.get("completion_tokens", 0),
                "cost_usd": st.get("cost_usd", 0.0), "error": crash,
                "history": s.get("history", []), "trace": s.get("trace", []),
            }
            f.write(json.dumps(row, default=str) + "\n")
            f.flush()
            print(f"[{i}/{len(tasks)}] {t['id']:10s} {'OK ' if ok else 'BAD'} {row['stop_reason']:14s} "
                  f"calls={row['model_calls']} answer={str(s.get('final_answer'))[:60]!r}")
    print("Saved", a.out)
