# Fine-tuning small models for tool calling: SFT vs. DPO vs. Flan-T5

CS6120 project. Three ways of teaching a model to turn a user query plus a list of tools into
the right tool calls, trained on the same 10,000 examples of
[Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)
and compared on held-out xLAM examples and in a small LangGraph agent with real tools.

| Approach | Model | Training |
|---|---|---|
| 1. SFT | Qwen2.5-7B-Instruct | QLoRA (4-bit NF4 base, LoRA r=16 on all linear layers) |
| 2. DPO + SFT anchor | Qwen2.5-7B-Instruct | QLoRA, chosen = correct call, rejected = corrupted call |
| 3. Full fine-tune | Flan-T5-Large (780M) | all weights, 2 and 5 epochs |

The model must answer with only a JSON list of calls:
`[{"name": "tool_name", "arguments": {"arg": "value"}}]`.
The prompt is defined once in `data/common.py` and shared by all Qwen approaches.

## Demo (no training needed)

Open **`demo.ipynb`** to see every step with saved outputs, including live runs of the trained
models on an NVIDIA RTX 5060 Laptop GPU. Nothing needs to be run or downloaded to read it.

To run it yourself, open it in VS Code or Jupyter from the repository's main folder and click
**Run All**. Steps 1–5 (all results, scored from the saved predictions) run on any computer in
seconds. Steps 6–7 (live models) need an NVIDIA GPU (about 8 GB) with bitsandbytes, about 16 GB
of RAM, and a one-time download of Qwen2.5-7B-Instruct (about 15 GB); without a GPU they are
skipped automatically. The trained SFT and DPO adapters are included as `*.tar.gz`.
The web-search task in step 7 also needs a free Tavily API key (https://app.tavily.com): copy
`.env.example` to `.env` and add `TAVILY_API_KEY`. Without it, that task is skipped.

## Results (500 held-out xLAM examples)

| Model | Valid JSON | Exact match | Full-call F1 |
|---|---|---|---|
| Base Qwen2.5-7B (no training) | 95.2% | 76.4% | 83.3% |
| **SFT (QLoRA)** | **99.6%** | **84.2%** | **87.8%** |
| DPO + SFT anchor (QLoRA) | 92.6% | 76.2% | 82.8% |
| Flan-T5-Large, 2 epochs | 98.6% | 69.4% | 75.9% |
| Flan-T5-Large, 5 epochs | 98.2% | 73.2% | 79.3% |
| Reference: Qwen2.5-14B (no training, Ollama) | 99.6% | 78.6% | 84.8% |

SFT is the only method that clearly beats the base model, and the fine-tuned 7B also beats an
untrained 14B. In the 35-task agent benchmark, tasks solved with the right tools: SFT 22,
Flan-T5 (5 epochs) 19, DPO 18, base 16. Full tables are in `demo.ipynb` and `results/`.

## Layout

```
data/       prepare.py (split), common.py (shared prompt), format_sft.py, format_dpo.py, format_t5.py
sft/        train.py (SFT with LoRA / QLoRA), smoketest.py
dpo/        train.py (DPO + SFT anchor with LoRA / QLoRA)
t5/         train.py (Flan-T5 full fine-tune)
eval/       predict.py (Qwen, optional adapter), predict_t5.py, predict_ollama.py (14B reference),
            score.py, error_analysis.py
agent/      tools.py (web_search, calculator, python_exec), agent.py (LangGraph loop),
            models.py (Qwen / T5 wrappers), run_benchmark.py, tasks.json (35 tasks)
results/    predictions, scores, error analysis, agent runs, training metrics
tests/      unit tests (prompt format, scoring, tools, agent loop); no GPU or internet needed
demo.ipynb  the whole project demo: all results, plus live runs of the trained models (GPU)
*.tar.gz    trained SFT and DPO LoRA adapters
```

## Setup

```bash
pip install torch            # the build for your CUDA version
pip install -r requirements.txt
pip install bitsandbytes     # GPU machine only, for --four_bit
cp .env.example .env         # then add your TAVILY_API_KEY (agent web search)
```

Run every command from the repository root. Training and 7B evaluation were run on one NVIDIA L4 (24 GB).

## Unit tests

```bash
pip install pytest
python -m pytest tests -q
```

21 tests check the shared prompt format, JSON parsing and scoring, every error type, the
calculator and Python tools, and the agent loop (using a fake model). They need no GPU,
no model download and no internet, and take a few seconds.

## Reproducing

```bash
# 1. Data: 10,000 train / 1,000 test, shuffled with seed 42
python data/prepare.py
python data/format_sft.py
python data/format_dpo.py
python data/format_t5.py

# 2. Training (effective batch 32 for all three)
python3 sft/train.py --model Qwen/Qwen2.5-7B-Instruct --n 0 --batch 4 --four_bit --out results/sft-r16
python3 dpo/train.py --model Qwen/Qwen2.5-7B-Instruct --n 0 --batch 4 --accum 8 --four_bit --out results/dpo-r16
python3 t5/train.py  --model google/flan-t5-large --n 0 --epochs 2 --bf16 --out results/t5-large
python3 t5/train.py  --model google/flan-t5-large --n 0 --epochs 5 --bf16 --out results/t5-large-5ep

# Or use the trained adapters instead of training SFT / DPO:
tar xzf sft-r16.tar.gz -C results/ && tar xzf dpo-r16.tar.gz -C results/

# 3. Single-step evaluation on the full test set (--n 0 = all 1,000 examples)
python3 eval/predict.py --model Qwen/Qwen2.5-7B-Instruct --four_bit --n 0 --out results/preds-base-1000.jsonl
python3 eval/predict.py --model Qwen/Qwen2.5-7B-Instruct --four_bit --n 0 --adapter results/sft-r16 --out results/preds-sft-1000.jsonl
python3 eval/predict.py --model Qwen/Qwen2.5-7B-Instruct --four_bit --n 0 --adapter results/dpo-r16 --out results/preds-dpo-1000.jsonl
python3 eval/predict_t5.py --model results/t5-large     --n 0 --out results/preds-t5-1000.jsonl
python3 eval/predict_t5.py --model results/t5-large-5ep --n 0 --out results/preds-t5-5ep-1000.jsonl
python eval/score.py results/preds-sft-1000.jsonl
python eval/error_analysis.py results/preds-*-1000.jsonl

# 4. Agent benchmark (35 tasks; base Qwen writes every final answer)
python3 agent/run_benchmark.py --name none   --four_bit --no_tools
python3 agent/run_benchmark.py --name base   --four_bit
python3 agent/run_benchmark.py --name sft    --four_bit --adapter results/sft-r16
python3 agent/run_benchmark.py --name dpo    --four_bit --adapter results/dpo-r16
python3 agent/run_benchmark.py --name t5-2ep --four_bit --t5 results/t5-large
python3 agent/run_benchmark.py --name t5-5ep --four_bit --t5 results/t5-large-5ep

# 5. Reference: untrained Qwen2.5-14B served by Ollama, same prompt and test examples
ollama pull qwen2.5:14b
python eval/predict_ollama.py --model qwen2.5:14b --n 500 --out results/preds-qwen14b-500.jsonl

# 6. All results in one place, plus live runs of the trained models: open demo.ipynb and Run All
```

## Metrics

Single-step (`eval/score.py`, `eval/error_analysis.py`):

- **Valid JSON**: the output parses as a list of call objects.
- **Tool set match** (`score.py`, per example): the sorted tool names equal the correct ones.
- **Exact match**: every call, name and arguments, equals the correct answer (order ignored).
- **Tool-name / Full-call P / R / F1** (`error_analysis.py`, per call): precision and recall over
  individual calls, comparing tool names only or whole calls.
- **Main error per example**: invalid_format, extra_call, missed_call, wrong_tool, missing_arg,
  extra_arg, wrong_type, wrong_value.

Agent (`agent/run_benchmark.py`):

- **Success**: the final answer contains the expected number or word.
- **Right tools**: every tool the task needs was called.
- **Solved with right tools**: both. Base Qwen writes every final answer and knows many of the
  answers already (capitals, dates, small arithmetic), so Success alone overstates tool calling.
  The `--no_tools` run measures that knowledge directly.

## Notes

- 4-bit loading uses NF4 everywhere (training, `eval/predict.py`, `agent/models.py`), so adapters
  are evaluated on the same quantized base they were trained on. An earlier evaluation loaded the
  base model in FP4 by mistake; all Qwen results in `results/` were re-run with NF4 after the fix.
- The 14B reference runs through Ollama, which uses its own 4-bit quantization, so it is a reference
  point rather than an exactly matched comparison.
- `results/*-500.jsonl` use the first 500 of the 1,000 test examples. `results/*-7b.jsonl` are early
  100-example runs.
- Flan-T5's vocabulary lacks `{ } < ~ \ ^ \``; they are added as new tokens, initialized from similar
  characters. Training examples longer than 1024 input / 256 target tokens are dropped (9,327 kept);
  the test set is not filtered.
- `python_exec` runs model-written code in a separate process with a timeout, an empty working
  folder, no inherited environment variables and (on Linux) CPU / memory / file-size limits. It is
  not a full sandbox: run the agent in a container for untrusted use.
- The trained Flan-T5-Large models are on Hugging Face: 
  [5 epochs](https://huggingface.co/Abishek1310/flan-t5-large-toolcall-5ep) and
  [2 epochs](https://huggingface.co/Abishek1310/flan-t5-large-toolcall-2ep). Their saved
  predictions and agent runs are in `results/` and are scored in `demo.ipynb`.
