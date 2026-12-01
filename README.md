# Training Small Models for Reliable Tool-Calling Agents

SFT (QLoRA, Qwen-2.5 7B) vs. DPO (QLoRA, Qwen-2.5 7B) vs. full fine-tuning (Flan-T5-Large),
all trained on the same 10k xLAM examples and evaluated under identical conditions.
CS6120, Northeastern, Dec 2026.

```
data/    prepare.py (split, seed 42), common.py (shared prompt), format_sft.py, format_t5.py
sft/     Approach 1: train.py (SFT + QLoRA)
dpo/     Approach 2: build_pairs.py (preference pairs), train.py (DPO + QLoRA, from the base model)
t5/      Approach 3: train.py (Flan-T5 full fine-tuning)
agent/   LangGraph agent: tools.py, backends.py (Qwen / T5 / API), graph.py, run.py
eval/    predict*.py, score.py (xLAM), bfcl_prepare.py + score_bfcl.py (BFCL),
         agent_tasks.jsonl + run_agent_benchmark.py + score_agent.py, plot.py
scripts/ run_gpu.sh: every GPU job in order, resumable
```

## Setup
```
conda create -n toolcall python=3.11 -y
conda activate toolcall
pip install -r requirements.txt      # + bitsandbytes on the GPU machine
hf auth login                        # xLAM is gated: accept its terms first
```

## Local smoke test (small models, ~200 examples)
```
python data/prepare.py
python data/format_sft.py
python data/format_t5.py
python dpo/build_pairs.py
python sft/train.py --n 50
python dpo/train.py --n 50
python t5/train.py --model google/flan-t5-small --n 200
python eval/predict_t5.py --model results/t5-test --n 20 --out results/preds-t5-test.jsonl
python eval/score.py results/preds-t5-test.jsonl
python agent/run.py --task "What is 15% of 2480 plus the square root of 1764?"
```

## Full run on the L4
```
nohup bash scripts/run_gpu.sh > results/run_gpu.log 2>&1 &
```
Order: SFT r16 (already trained, unpacked from `sft-r16.tar.gz`) → Flan-T5-Large → DPO →
SFT r8 ablation → xLAM + BFCL predictions for every model → agent benchmark → tables and plots
in `results/`. Re-run the same command after a Spot interruption. To add the API baseline, put
the key in `.env` and run with `API_MODEL=gpt-4o-mini PRICE_IN=... PRICE_OUT=...`.
See `eval/README.md` for what each metric means.

## Things to know (found while building and testing)
- **Flan-T5 cannot write `{` or `}`.** They are missing from its vocabulary. `t5/train.py` adds
  them (plus `< ~ ^ \` and the backtick) as new tokens in spare embedding rows. Do not call
  `resize_token_embeddings` on Flan-T5 under transformers 5: it re-ties the output layer and
  wrecks the model (loss 1.3 → ~1300).
- **Never use fp16 with T5** (NaN loss). Use `--bf16`.
- **TRL 1.19's DPO truncates from the end** (`max_length`, default 1024), which can cut off the
  answers being compared. `dpo/train.py` uses 2048 and drops longer pairs.
- **No training example is "no tool fits".** xLAM always has an answer, so BFCL irrelevance and
  the agent's no_tool tasks test something none of the models was trained for.
- **The models were trained on single-turn calls.** In the agent they must read tool results and
  then call `final_answer`; the untrained 0.5B model never does (it loops or hits the step limit).
- **Base Qwen's main failure is format.** Most of its invalid outputs are `["tool", {...}]`
  instead of `[{"name", "arguments"}]`.
- **Exact match (strict) counts `95` vs `95.0` as wrong.** `score.py` also reports a
  number-normalized exact match.
- `predict.py` now uses `max_new_tokens=512` (was 256) so long multi-call answers aren't cut off.
  The 100-example Approach 1 files in `results/` were made with 256.
