# Runs one model as the agent's tool caller on all benchmark tasks, then scores it.
# The final answer is always written by base Qwen, so differences come from tool calling.
#
# GPU examples:
#   python3 agent/run_benchmark.py --name base --four_bit
#   python3 agent/run_benchmark.py --name sft  --four_bit --adapter results/sft-r16
#   python3 agent/run_benchmark.py --name dpo  --four_bit --adapter results/dpo-r16
#   python3 agent/run_benchmark.py --name t5   --four_bit --t5 results/t5-large
#   python3 agent/run_benchmark.py --name none --four_bit --no_tools   (baseline: base Qwen answers alone)
#
# The no-tools baseline shows how many tasks base Qwen solves from its own knowledge.
# "Solved with right tools" counts a task only if the answer is right AND the needed tools were used,
# so it measures tool calling instead of what the answering model already knows.
#
# Laptop test (small model, first 3 tasks):
#   python agent/run_benchmark.py --name test --model Qwen/Qwen2.5-0.5B-Instruct --n 3

import argparse
import json
import re
import sys

sys.path.append("agent")
from agent import build_agent, run_task
from models import Qwen, T5

p = argparse.ArgumentParser()
p.add_argument("--name", required=True, help="label used in the output file name")
p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
p.add_argument("--adapter", default=None, help="LoRA adapter for the tool caller (SFT or DPO)")
p.add_argument("--t5", default=None, help="trained T5 folder; if given, T5 is the tool caller")
p.add_argument("--four_bit", action="store_true")
p.add_argument("--no_tools", action="store_true", help="baseline: never call a tool, base Qwen answers alone")
p.add_argument("--n", type=int, default=0, help="number of tasks (0 = all)")
args = p.parse_args()


def is_correct(answer, task):
    """Number tasks: any number in the answer equals the expected one.
    Text tasks: any expected word appears in the answer as a whole word."""
    if task["type"] == "number":
        numbers = re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))
        return any(abs(float(x) - float(task["expected"][0])) < 1e-6 for x in numbers)
    return any(re.search(r"\b" + re.escape(e.lower()) + r"\b", answer.lower()) for e in task["expected"])


def right_tools(calls, task):
    """True if, for every required tool group, at least one of its tools was used."""
    used = {c.get("name") for c in calls}
    return all(any(t in used for t in group) for group in task["tools"])


#  Models: base Qwen always writes the final answer 
qwen = Qwen(args.model, adapter=args.adapter, four_bit=args.four_bit)
if args.no_tools:
    tool_caller = lambda query: "[]"   # an empty list of calls: go straight to the answer
elif args.t5:
    tool_caller = T5(args.t5).tool_call
else:
    tool_caller = qwen.tool_call
agent = build_agent(tool_caller, qwen.answer)

tasks = json.load(open("agent/tasks.json", encoding="utf-8"))
if args.n:
    tasks = tasks[:args.n]

#  Run every task 
rows = []
for task in tasks:
    r = run_task(agent, task["question"])
    r.update(id=task["id"], category=task["category"], question=task["question"], expected=task["expected"],
             correct=is_correct(r["answer"], task), right_tools=right_tools(r["calls"], task))
    rows.append(r)
    print(f"{task['id']:>2} {'OK ' if r['correct'] else 'BAD'} {r['seconds']:>5}s  {r['answer'][:60]!r}")

with open(f"results/agent-{args.name}.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

#  Summary 
n = len(rows)
print(f"\n== {args.name} ({n} tasks) ==")
print(f"Task success:      {sum(r['correct'] for r in rows) / n:.1%}")
print(f"Right tools used:  {sum(r['right_tools'] for r in rows) / n:.1%}")
print(f"Solved with right tools: {sum(r['correct'] and r['right_tools'] for r in rows) / n:.1%}")
for cat in dict.fromkeys(r["category"] for r in rows):
    group = [r for r in rows if r["category"] == cat]
    print(f"  {cat:<11} success {sum(r['correct'] for r in group)}/{len(group)}"
          f"   right tools {sum(r['right_tools'] for r in group)}/{len(group)}")
print(f"Avg steps:        {sum(r['steps'] for r in rows) / n:.2f}")
print(f"Avg tool calls:    {sum(r['tool_calls'] for r in rows) / n:.2f}")
print(f"Tool errors:       {sum(r['tool_errors'] for r in rows)}")
print(f"Invalid outputs:   {sum(r['invalid'] for r in rows)}")
print(f"Avg seconds/task:  {sum(r['seconds'] for r in rows) / n:.1f}")
