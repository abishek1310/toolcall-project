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


def header(title):
    print(f"\n{title}\n", flush=True)


#  1. Single-step tool calling 
def single_step():
    header("1. Single-step tool calling (same 500 held-out xLAM examples)")
    files = [f"results/preds-{m}-500.jsonl" for m in MODELS if os.path.exists(f"results/preds-{m}-500.jsonl")]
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
    names = {"base": "base", "sft": "sft", "dpo": "dpo", "t5-2ep": "t5", "t5-5ep": "t5-5ep"}
    print(f"{'Model':<45}{'Success':>9}{'RightTools':>11}{'Steps':>7}{'Invalid':>8}{'Sec':>6}")
    for file_name, model in names.items():
        path = f"results/agent-{file_name}.jsonl"
        if not os.path.exists(path):
            continue
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        n = len(rows)
        success = sum(r["correct"] for r in rows)
        print(f"{MODELS[model]:<45}{success:>4}/{n:<4}{sum(r['right_tools'] for r in rows) / n:>11.0%}"
              f"{sum(r['steps'] for r in rows) / n:>7.2f}{sum(r['invalid'] for r in rows):>8}"
              f"{sum(r['seconds'] for r in rows) / n:>6.1f}")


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