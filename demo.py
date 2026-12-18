# demo.py 
# Part A runs on any computer (plain Python, no GPU, no extra packages):
#   1. Setup check
#   2. Single-step evaluation: scores every model's saved predictions on 500 held-out xLAM examples
#   3. Example predictions: the same test examples, answered by each model
#   4. Training compute and cost
#   5. Agent benchmark: results on 35 tasks, plus one task replayed step by step
#
# Part B runs only on a computer with an NVIDIA GPU (it is skipped automatically otherwise):
#   6. Live single-step: base Qwen, SFT and DPO answer test prompts right now, scored on the spot
#   7. Live agent: the models solve tasks with real tools (calculator, Python, web search)


import argparse
import json
import os
import re
import subprocess
import sys
import tarfile

# Print any character safely, also in the Windows console
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
GPU_PRICE = 0.85  # approximate $/hour for one NVIDIA L4 VM (g2-standard-8)

# Saved prediction files (first 500 of the 1,000 held-out test examples) and their labels
MODELS = {
    "base":   "Base Qwen-2.5 7B (no training)",
    "sft":    "SFT (QLoRA, Qwen 7B)",
    "dpo":    "DPO + SFT anchor (QLoRA, Qwen 7B)",
    "t5":     "Flan-T5-Large, 2 epochs (full fine-tune)",
    "t5-5ep": "Flan-T5-Large, 5 epochs (full fine-tune)",
}


def header(title):
    print(f"\n\n{title}\n", flush=True)


def short(text, limit=160):
    """Shorten long outputs so they fit on one screen."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + " ..."


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


# Scoring rules (the same rules as eval/score.py)
def parse_calls(text):
    """The model's text output -> list of tool calls, or None if it isn't valid."""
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


def is_exact(prediction, answer):
    """True if every call (tool name and all arguments) equals the correct answer, in any order."""
    pred = parse_calls(prediction)
    if pred is None:
        return False
    gold = json.loads(answer)
    return sorted(json.dumps(c, sort_keys=True) for c in pred) == sorted(json.dumps(c, sort_keys=True) for c in gold)


# PART A: runs on any computer

# 1. Setup check
def has_gpu():
    """True only if PyTorch sees an NVIDIA GPU and bitsandbytes (4-bit loading) is installed."""
    try:
        import torch
        import bitsandbytes  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


def setup_check(gpu):
    header("1. Setup check")
    print(f"Python:           {sys.version.split()[0]}")
    if gpu:
        import torch
        print(f"GPU:              {torch.cuda.get_device_name(0)} -> live demos (steps 6 and 7) will run")
    else:
        print("GPU:              not used -> steps 1-5 only (live demos need an NVIDIA GPU + bitsandbytes)")
    missing = [f for f in [f"results/preds-{m}-500.jsonl" for m in MODELS] if not os.path.exists(f)]
    print("Saved results:    " + ("all found" if not missing else f"missing {missing}"))


# 2. Single-step evaluation
def single_step():
    header("2. Single-step evaluation (same 500 held-out xLAM examples for every model)")
    print("Each model's saved predictions are compared with xLAM's correct tool calls.\n")
    files = [f"results/preds-{m}-500.jsonl" for m in MODELS if os.path.exists(f"results/preds-{m}-500.jsonl")]
    # Reuse the project's error analysis script: metrics + error categories
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    subprocess.run([sys.executable, "eval/error_analysis.py", *files], env=env)
    print("\nExact match = the whole answer is right. F1 gives partial credit per call.")


# 3. Example predictions
def examples(k=3):
    header("3. Example predictions (same test examples, every model)")
    preds = {m: read_jsonl(f"results/preds-{m}-500.jsonl") for m in MODELS
             if os.path.exists(f"results/preds-{m}-500.jsonl")}
    if "sft" not in preds:
        print("(SFT predictions not found)")
        return
    # Pick short examples (so they show in full) where SFT is right but another model is wrong
    shown = 0
    for i, row in enumerate(preds["sft"]):
        if len(row["answer"]) > 150:
            continue
        right = {m: is_exact(p[i]["prediction"], p[i]["answer"]) for m, p in preds.items()}
        if right["sft"] and not all(right.values()):
            shown += 1
            print(f"Example {shown} (test id {row['id']})")
            print(f"  Correct answer: {short(row['answer'], 200)}")
            for m, p in preds.items():
                mark = "RIGHT" if right[m] else "WRONG"
                print(f"  {MODELS[m]:<42} {mark:<6} {short(p[i]['prediction'], 200)}")
            print()
        if shown == k:
            break


# 4. Training compute
def compute():
    header("4. Training compute and cost (1x NVIDIA L4, 24 GB; already done, not repeated)")
    # SFT ran before metrics.json saving was added; these numbers are from its training log.
    runs = {"sft": {"train_runtime": 9480, "n_examples": 10000, "steps": 313, "epoch": 1}}
    for name, path in [("dpo", "results/dpo-r16/metrics.json"),
                       ("t5", "results/t5-large/metrics.json"),
                       ("t5-5ep", "results/t5-large-5ep/metrics.json")]:
        if os.path.exists(path):
            runs[name] = json.load(open(path))
    print(f"{'Model':<45}{'Examples':>9}{'Epochs':>8}{'Steps':>7}{'Hours':>7}{'Cost':>8}")
    for name, m in runs.items():
        hours = m["train_runtime"] / 3600
        print(f"{MODELS[name]:<45}{m['n_examples']:>9}{m['epoch']:>8g}{m['steps']:>7}"
              f"{hours:>7.2f}{'$' + format(hours * GPU_PRICE, '.2f'):>8}")
    print(f"(Cost = hours x ${GPU_PRICE}/hour, an estimate.)")


# 5. Agent benchmark
def agent_results():
    header("5. Agent benchmark (LangGraph, 3 tools, 35 tasks; base Qwen writes all final answers)")
    names = {"none": "No tools (base Qwen answers alone)", "base": MODELS["base"], "sft": MODELS["sft"],
             "dpo": MODELS["dpo"], "t5-2ep": MODELS["t5"], "t5-5ep": MODELS["t5-5ep"]}
    runs = {}
    print(f"{'Model':<45}{'Success':>9}{'RightTools':>11}{'Solved+Tools':>13}{'Steps':>7}{'Invalid':>8}{'Sec':>6}")
    for key, label in names.items():
        path = f"results/agent-{key}.jsonl"
        if not os.path.exists(path):
            continue
        rows = runs[key] = read_jsonl(path)
        n = len(rows)
        print(f"{label:<45}{sum(r['correct'] for r in rows):>4}/{n:<4}"
              f"{sum(r['right_tools'] for r in rows) / n:>11.0%}"
              f"{sum(r['correct'] and r['right_tools'] for r in rows):>8}/{n:<4}"
              f"{sum(r['steps'] for r in rows) / n:>7.2f}{sum(r['invalid'] for r in rows):>8}"
              f"{sum(r['seconds'] for r in rows) / n:>6.1f}")
    print("Success: answer is right. RightTools: the needed tools were called.\n"
          "Solved+Tools: both, so it doesn't count answers base Qwen already knew without tools.")

    # Replay one multi-step task from the saved runs
    if "sft" in runs:
        task = next((r for r in runs["sft"] if "multi" in r.get("category", "") and r["correct"]), runs["sft"][0])
        print(f"\nOne multi-step task, replayed from the saved runs:\nQuestion: {task['question']}  "
              f"(expected: {', '.join(task['expected'])})")
        for key in ["base", "sft", "dpo", "t5-5ep"]:
            row = next((r for r in runs.get(key, []) if r["id"] == task["id"]), None)
            if row:
                calls = "; ".join(f"{c.get('name')}({short(json.dumps(c.get('arguments')), 60)})"
                                  for c in row["calls"]) or "no tool calls"
                mark = "RIGHT" if row["correct"] else "WRONG"
                print(f"  {names[key]:<42} {mark:<6} calls: {calls} -> answer: {short(row['answer'], 40)}")


# PART B: live demos, GPU only

def unpack_adapters():
    """Unpack the trained SFT and DPO LoRA adapters (*.tar.gz in the repo) into results/."""
    for name in ["sft-r16", "dpo-r16"]:
        if not os.path.exists(f"results/{name}/adapter_config.json"):
            print(f"Unpacking {name}.tar.gz ...")
            with tarfile.open(f"{name}.tar.gz") as tar:
                try:
                    tar.extractall("results", filter="data")  # Python 3.12+
                except TypeError:
                    tar.extractall("results")


def load_qwen():
    """Load base Qwen 7B once in 4-bit NF4 (as in training) and attach both trained adapters."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    unpack_adapters()
    print(f"\nLoading {BASE_MODEL} in 4-bit NF4 (the first run downloads about 15 GB) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=quant,
                                                dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(base, "results/sft-r16", adapter_name="sft")
    model.load_adapter("results/dpo-r16", adapter_name="dpo")
    model.eval()

    def generate(messages, which, max_new_tokens=256):
        """which = 'base' (adapters switched off), 'sft' or 'dpo'. Greedy, as in evaluation."""
        inputs = tok.apply_chat_template(messages, add_generation_prompt=True,
                                         return_tensors="pt", return_dict=True).to(model.device)
        with torch.no_grad():
            if which == "base":
                with model.disable_adapter():
                    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            else:
                model.set_adapter(which)
                out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    return generate


def test_examples(n):
    """The first n held-out test examples. Uses data/demo_examples.json if present,
    else data/test.jsonl, else downloads xLAM (same seed-42 split as data/prepare.py)."""
    if os.path.exists("data/demo_examples.json"):
        rows = json.load(open("data/demo_examples.json", encoding="utf-8"))
    elif os.path.exists("data/test.jsonl"):
        rows = read_jsonl("data/test.jsonl")[:50]
    else:
        try:
            from datasets import load_dataset
            print("Downloading the xLAM test split (needs a Hugging Face login with xLAM access) ...")
            ds = load_dataset("Salesforce/xlam-function-calling-60k", split="train").shuffle(seed=42)
            rows = [dict(r) for r in ds.select(range(10000, 10050))]
        except Exception as e:
            print(f"Could not load the test data ({short(e, 100)}). Skipping step 6.")
            return None
    # Save a small copy so later runs (and other computers) don't need the download
    if not os.path.exists("data/demo_examples.json"):
        json.dump(rows[:50], open("data/demo_examples.json", "w", encoding="utf-8"))
    return rows[:n]


# 6. Live single-step
def live_single_step(generate, n):
    header(f"6. Live single-step: base, SFT and DPO answer {n} held-out test examples now")
    rows = test_examples(n)
    if not rows:
        return
    sys.path.append("data")
    from common import build_prompt  # the same prompt the models were trained and evaluated with

    saved = {m: read_jsonl(f"results/preds-{m}-500.jsonl") for m in ["base", "sft", "dpo"]}
    scores = {"base": 0, "sft": 0, "dpo": 0}
    for i, ex in enumerate(rows):
        answer = json.dumps(json.loads(ex["answers"]))
        print(f"Example {i + 1}: {short(ex['query'], 120)}")
        print(f"  Correct answer: {short(answer, 120)}")
        for m in scores:
            pred = generate(build_prompt(ex), m)
            right = is_exact(pred, answer)
            scores[m] += right
            same = "same as saved run" if saved[m][i]["prediction"].strip() == pred.strip() else "differs from saved run"
            print(f"  {MODELS[m]:<36} {'RIGHT' if right else 'WRONG':<6} {short(pred, 80)}  ({same})")
        print()
    print("Live exact match: " + ", ".join(f"{m} {s}/{len(rows)}" for m, s in scores.items()))


# 7. Live agent
def live_agent(generate):
    header("7. Live agent: each model calls real tools to solve benchmark tasks")
    from dotenv import load_dotenv
    load_dotenv()
    has_key = bool(os.getenv("TAVILY_API_KEY"))
    os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY") or "missing"  # lets the tools load without a key
    sys.path.append("agent")
    sys.path.append("data")
    from agent import build_agent, run_task
    from common import build_prompt
    from models import ANSWER_SYSTEM, results_text
    from tools import TOOLS

    tasks = json.load(open("agent/tasks.json", encoding="utf-8"))
    # One calculator task, one Python task, and one multi-step task if web search is available
    picks = [next(t for t in tasks if t["category"] == "calculator"),
             next(t for t in tasks if t["category"] == "python")]
    multi = [t for t in tasks if "multi" in t["category"]]
    if has_key and multi:
        picks.append(multi[0])
    if not has_key:
        print("(No TAVILY_API_KEY in .env, so web-search tasks are skipped.)\n")

    def is_correct(answer, task):  # same rule as agent/run_benchmark.py
        if task["type"] == "number":
            numbers = re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))
            return any(abs(float(x) - float(task["expected"][0])) < 1e-6 for x in numbers)
        return any(re.search(r"\b" + re.escape(e.lower()) + r"\b", answer.lower()) for e in task["expected"])

    def right_tools(calls, task):  # same rule as agent/run_benchmark.py
        used = {c.get("name") for c in calls}
        return all(any(t in used for t in group) for group in task["tools"])

    # Base Qwen always writes the final answer, so differences come only from tool calling
    def answerer(question, results):
        messages = [{"role": "system", "content": ANSWER_SYSTEM},
                    {"role": "user", "content": f"Question: {question}\n\nTool results:\n{results_text(results)}"}]
        return generate(messages, "base", 64)

    for task in picks:
        print(f"Task: {task['question']}  (expected: {', '.join(task['expected'])})")
        for m in ["base", "sft", "dpo"]:
            caller = lambda query, m=m: generate(build_prompt({"tools": json.dumps(TOOLS), "query": query}), m)
            r = run_task(build_agent(caller, answerer), task["question"])
            calls = "; ".join(f"{c.get('name')}({short(json.dumps(c.get('arguments')), 50)})"
                              for c in r["calls"]) or "no tool calls"
            answer_ok, tools_ok = is_correct(r["answer"], task), right_tools(r["calls"], task)
            mark = "SOLVED" if answer_ok and tools_ok else "RIGHT ANSWER, WRONG TOOLS" if answer_ok else "WRONG"
            print(f"  {MODELS[m]:<36} {mark:<25} calls: {calls} -> answer: {short(r['answer'], 40)} ({r['seconds']}s)")
        print()
    print("SOLVED: right answer AND the needed tool was used (the Solved+Tools metric).\n"
          "RIGHT ANSWER, WRONG TOOLS: base Qwen knew the answer, but the tool calling was wrong or missing.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run the whole project demo (no training).")
    p.add_argument("--n", type=int, default=5, help="number of live test examples in step 6")
    p.add_argument("--no_live", action="store_true", help="skip the GPU live demos")
    args = p.parse_args()

    # Run from the repository root, wherever the command is typed
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    print("Training Small Models for Reliable Tool Calling - CS6120, Team 7")
    print("SFT vs. DPO vs. full fine-tuning, trained on 10,000 xLAM examples. Nothing is retrained here.")

    gpu = has_gpu() and not args.no_live
    setup_check(gpu)
    single_step()
    examples()
    compute()
    agent_results()

    if gpu:
        generate = load_qwen()
        live_single_step(generate, args.n)
        live_agent(generate)
    else:
        print("\n\nSteps 6-7 (live models) skipped: they need an NVIDIA GPU with bitsandbytes.")

    print("\nDone.")
