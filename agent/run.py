# Try the agent on one task.
#
#   python agent/run.py --task "What is 15% of 2480 plus the square root of 1764?"
#   python agent/run.py --backend qwen --model Qwen/Qwen2.5-7B-Instruct --four_bit --adapter results/sft-r16 --task "..."
#   python agent/run.py --backend t5 --model results/t5-large --task "..."
#   python agent/run.py --backend api --model gpt-4o-mini --task "..."

import argparse
import json

from backends import add_backend_args, make_backend
from graph import build_agent, run_task

ap = argparse.ArgumentParser()
add_backend_args(ap)
ap.add_argument("--task", required=True)
ap.add_argument("--max_steps", type=int, default=8)
a = ap.parse_args()

agent = build_agent(make_backend(a), max_steps=a.max_steps)
s = run_task(agent, a.task, a.max_steps)
for i, h in enumerate(s["history"], 1):
    print(f"{i}. {json.dumps(h['call'])}\n   -> {h['result'][:300]}")
print("\nFinal answer:", s["final_answer"])
print("Stop reason: ", s["stop_reason"], "| model calls:", s["steps"])
print("Stats:       ", json.dumps(s["stats"]))
