# demo.py - shows all project results from the saved result files 

import argparse
import json
import os
import subprocess
import sys

GPU_PRICE = 0.85  # approximate $/hour for one NVIDIA L4 VM (g2-standard-8)

# Models in the order they appear in the tables
MODELS = {
    "base":   "Base Qwen-2.5 7B (no training)",
    "sft":    "SFT (QLoRA, Qwen 7B)",
    "dpo":    "DPO + SFT anchor (QLoRA, Qwen 7B)",
    "t5":     "Flan-T5-Large, 2 epochs (full fine-tune)",
    "t5-5ep": "Flan-T5-Large, 5 epochs (full fine-tune)",
}
NO_TOOLS = "No tools (base Qwen answers alone)"  # agent baseline only


def header(title):
    print(f"\n{title}\n", flush=True)


#  1. Single-step tool calling 
def single_step():
    # Use the full 1,000-example test set once every model has it; otherwise the first 500.
    # Sizes are never mixed, so all models in the table are scored on the same examples.
    models = [m for m in MODELS if os.path.exists(f"results/preds-{m}-500.jsonl")
              or os.path.exists(f"results/preds-{m}-1000.jsonl")]
    size = "1000" if all(os.path.exists(f"results/preds-{m}-1000.jsonl") for m in models) else "500"
    header(f"1. Single-step tool calling (same {size} held-out xLAM examples)")
    files = [f"results/preds-{m}-{size}.jsonl" for m in models if os.path.exists(f"results/preds-{m}-{size}.jsonl")]
    # Reuse the error analysis script: prints metrics + error categories
    subprocess.run([sys.executable, "eval/error_analysis.py", *files])


#  2. Training compute 
def compute():
    header("2. Training compute and cost (1x NVIDIA L4, 24 GB)")
    # SFT ran before metrics.json saving was added; these numbers are from its training log.
    runs = {
        "sft": {"train_runtime": 9480, "n_examples": 10000, "steps": 313, "epoch": 1},
    }
    for name, path in [("dpo", "results/dpo-r16/metrics.json"),
                       ("t5", "results/t5-large/metrics.json"),
                       ("t5-5ep", "results/t5-large-5ep/metrics.json")]:
        if os.path.exists(path):
            runs[name] = json.load(open(path))

    print(f"{'Model':<45}{'Examples':>9}{'Epochs':>8}{'Steps':>7}{'Hours':>7}{'Cost':>8}")
    for name, m in runs.items():
        hours = m["train_runtime"] / 3600
        print(f"{MODELS[name]:<45}{m['n_examples']:>9}{m['epoch']:>8g}{m['steps']:>7}{hours:>7.2f}{'$' + format(hours * GPU_PRICE, '.2f'):>8}")
    print(f"(Cost = hours x ${GPU_PRICE}/hour, an estimate.)")


#  3. Agent benchmark 
def agent():
    header("3. Agent benchmark (LangGraph, 3 tools, 35 tasks; base Qwen writes all final answers)")
    names = {"none": NO_TOOLS, "base": MODELS["base"], "sft": MODELS["sft"], "dpo": MODELS["dpo"],
             "t5-2ep": MODELS["t5"], "t5-5ep": MODELS["t5-5ep"]}
    print(f"{'Model':<45}{'Success':>9}{'RightTools':>11}{'Solved+Tools':>13}{'Steps':>7}{'Invalid':>8}{'Sec':>6}")
    for file_name, label in names.items():
        path = f"results/agent-{file_name}.jsonl"
        if not os.path.exists(path):
            continue
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        n = len(rows)
        success = sum(r["correct"] for r in rows)
        solved_with_tools = sum(r["correct"] and r["right_tools"] for r in rows)
        print(f"{label:<45}{success:>4}/{n:<4}{sum(r['right_tools'] for r in rows) / n:>11.0%}"
              f"{solved_with_tools:>8}/{n:<4}"
              f"{sum(r['steps'] for r in rows) / n:>7.2f}{sum(r['invalid'] for r in rows):>8}"
              f"{sum(r['seconds'] for r in rows) / n:>6.1f}")
    print("Success: answer is right. RightTools: the needed tools were called.\n"
          "Solved+Tools: both, so it does not count answers base Qwen already knew without tools.")
    if not os.path.exists("results/agent-none.jsonl"):
        print("(No-tools baseline not run yet: python3 agent/run_benchmark.py --name none --four_bit --no_tools)")


#  4. Live demo 
def live(question, model, adapter, four_bit):
    header(f"4. Live agent demo\nQuestion: {question}")
    sys.path.append("agent")
    from agent import build_agent, run_task
    from models import Qwen

    qwen = Qwen(model, adapter=adapter, four_bit=four_bit)
    result = run_task(build_agent(qwen.tool_call, qwen.answer), question)
    for i, call in enumerate(result["calls"], 1):
        print(f"Tool call {i}: {json.dumps(call)}")
    print(f"Answer: {result['answer']}")
    print(f"Steps: {result['steps']}  |  Time: {result['seconds']}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", default=None, help="a question to run through the agent")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--adapter", default=None)
    p.add_argument("--four_bit", action="store_true")
    args = p.parse_args()

    single_step()
    compute()
    agent()
    if args.live:
        live(args.live, args.model, args.adapter, args.four_bit)