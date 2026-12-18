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
demo.ipynb  the whole project demo: all results, plus live runs of the trained models (GPU)
*.tar.gz    trained SFT and DPO LoRA adapters
```

## Setup

```bash
pip install torch            # the build for your CUDA version
pip install -r