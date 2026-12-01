# Evaluation

Run everything from the repo root. Every predict script writes one JSON line per example,
`{"id", "prediction", "answer", ...}`, so the scorers work for every model.

## 1. Predictions on the xLAM test set (1,000 examples)

```
python eval/predict.py --model Qwen/Qwen2.5-7B-Instruct --four_bit --n 0 --out results/preds-base-7b.jsonl
python eval/predict.py --model Qwen/Qwen2.5-7B-Instruct --four_bit --adapter results/sft-r16 --n 0 --out results/preds-sft-r16.jsonl
python eval/predict.py --model Qwen/Qwen2.5-7B-Instruct --four_bit --adapter results/sft-r8  --n 0 --out results/preds-sft-r8.jsonl
python eval/predict.py --model Qwen/Qwen2.5-7B-Instruct --four_bit --adapter results/dpo     --n 0 --out results/preds-dpo.jsonl
python eval/predict_t5.py --model results/t5-large --bf16 --n 0 --out results/preds-t5-large.jsonl
python eval/predict_api.py --model gpt-4o-mini --n 0 --price_in <USD/1M in> --price_out <USD/1M out> --out results/preds-gpt-4o-mini.jsonl
```

All predict scripts resume if stopped (re-run with the same `--out`). Add `--batch 8` to
`predict.py` on the GPU: batched output matched one-at-a-time output exactly in testing, and
it is several times faster. `latency_s` is per example, averaged over the batch.

## 2. Score

```
python eval/score.py results/preds-*.jsonl --csv results/xlam_table.csv --errors results/errors
```

| metric | meaning |
|---|---|
| Valid JSON | parses as a list of `{"name", "arguments"}` |
| Correct tools | same multiset of tool names (order ignored) |
| Args \| tools | of examples with correct tools, % with all arguments right |
| Exact (strict) | identical JSON (`95` ≠ `95.0`, `"5"` ≠ `5`). Same as the original scorer. |
| Exact (norm) | ints and floats compared by value; everything else strict |

Error categories (one per wrong example): `invalid_json`, `bad_format` (valid JSON but the
wrong shape, e.g. `["tool", {...}]`), `missed_call`, `extra_call`, `wrong_tool`, `missing_arg`,
`extra_arg`, `wrong_type` (e.g. `"7890"` vs `7890`), `wrong_value`.
`--errors` writes each model's wrong examples to a file for the error analysis.

## 3. BFCL v3 (simple, multiple, parallel, parallel_multiple, irrelevance; 1,240 examples)

```
python eval/bfcl_prepare.py
python eval/predict.py --model Qwen/Qwen2.5-7B-Instruct --four_bit --adapter results/sft-r16 --data data/bfcl/all.jsonl --n 0 --out results/bfcl-sft-r16.jsonl
python eval/predict_t5.py --model results/t5-large --bf16 --data data/bfcl/all.jsonl --n 0 --out results/bfcl-t5-large.jsonl
python eval/score_bfcl.py results/bfcl-*.jsonl --csv results/bfcl_table.csv --errors results/errors
```

Short on time? Use `python eval/bfcl_prepare.py --categories simple multiple`.
Scoring re-implements BFCL's AST checker. Each of BFCL's acceptable values counts as correct,
strings are compared after BFCL's normalization, and parallel calls can come in any order.
Fed its own gold answers, it scores 100% everywhere except one example
(`parallel_multiple_21`), where BFCL's answer gives a string for an array parameter.

## 4. Agent benchmark (38 tasks in `eval/agent_tasks.jsonl`)

```
python eval/run_agent_benchmark.py --backend qwen --model Qwen/Qwen2.5-7B-Instruct --four_bit --adapter results/sft-r16 --out results/agent-sft-r16.jsonl
python eval/score_agent.py results/agent-*.jsonl --csv results/agent_table.csv
```

Each result line keeps the model's raw outputs (`trace`) and the tool-call history, ready for
error analysis. Task types: calculation, python, search, search+calculation, and no_tool
(answer directly; any tool call counts as unnecessary).

## 5. Plots

```
pip install matplotlib
python eval/plot.py --xlam results/xlam_table.csv --bfcl results/bfcl_table.csv --out results/plots
```
