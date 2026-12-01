#!/usr/bin/env bash
# Runs every GPU job in order on the L4 VM (Linux). Safe to re-run after a Spot interruption:
# finished steps are skipped, interrupted training resumes from its last checkpoint, and the
# predict / benchmark scripts continue where they stopped.
#
#   cd toolcall-project && conda activate toolcall
#   nohup bash scripts/run_gpu.sh > results/run_gpu.log 2>&1 &
#   tail -f results/run_gpu.log
#
# Pick what to run:  STAGES="train eval" bash scripts/run_gpu.sh   (default: data train eval agent report)
# Optional API baseline in "eval"/"agent": put OPENAI_API_KEY in .env and set API_MODEL, PRICE_IN, PRICE_OUT
#   (USD per 1M tokens, from the provider's current price page).

set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 TOKENIZERS_PARALLELISM=false
STAGES="${STAGES:-data train eval agent report}"
QWEN=Qwen/Qwen2.5-7B-Instruct
T5=google/flan-t5-large
BATCH=${BATCH:-8}                  # generation batch size for predictions
API_MODEL=${API_MODEL:-}           # e.g. gpt-4o-mini; empty = skip API baseline
PRICE_IN=${PRICE_IN:-0}
PRICE_OUT=${PRICE_OUT:-0}
mkdir -p results/logs

has() { [[ " $STAGES " == *" $1 "* ]]; }
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }

# train <out_dir> <command...>: skip if finished, resume if a checkpoint exists
train() {
  local out=$1; shift
  if [[ -f "$out/adapter_config.json" || -f "$out/config.json" ]]; then log "skip (done): $out"; return; fi
  local resume=""
  if compgen -G "$out/checkpoint-*" > /dev/null; then resume="--resume"; log "resuming $out"; fi
  log "train -> $out"
  "$@" $resume 2>&1 | tee "results/logs/$(basename "$out").log"
}

run() { log "$*"; "$@"; }

# ------------------------------------------------------------------ data
if has data; then
  [[ -f data/train.jsonl ]] || run python data/prepare.py
  [[ -f data/sft_train.jsonl ]] || run python data/format_sft.py
  [[ -f data/t5_train.jsonl ]] || run python data/format_t5.py
  [[ -f data/dpo_train.jsonl ]] || run python dpo/build_pairs.py
  [[ -f data/bfcl/all.jsonl ]] || run python eval/bfcl_prepare.py
  # Abishek's finished rank-16 SFT adapter ships as a tarball
  [[ -d results/sft-r16 || ! -f sft-r16.tar.gz ]] || run tar xzf sft-r16.tar.gz -C results
fi

# ------------------------------------------------------------------ train
if has train; then
  # Approach 1: SFT rank-16 (already trained; retrains only if missing) and the rank-8 ablation.
  # Same settings as the original r16 run: batch 4 x grad-accum 8, 1 epoch, lr 2e-4.
  train results/sft-r16 python sft/train.py --model $QWEN --four_bit --n 0 --rank 16 --epochs 1 --batch 4 --out results/sft-r16
  # Approach 3: Flan-T5-Large, full fine-tuning (~2-3 h)
  train results/t5-large python t5/train.py --model $T5 --n 0 --epochs 2 --batch 4 --grad_accum 8 --lr 2e-4 --bf16 --gc --out results/t5-large
  # Approach 2: DPO from the base model (~6-8 h)
  train results/dpo python dpo/train.py --model $QWEN --four_bit --n 0 --rank 16 --batch 2 --grad_accum 16 --out results/dpo
  # Ablation last, so it is the one that gets cut if time runs out
  train results/sft-r8 python sft/train.py --model $QWEN --four_bit --n 0 --rank 8 --epochs 1 --batch 4 --out results/sft-r8
fi

# ------------------------------------------------------------------ eval (xLAM test + BFCL)
predict_qwen() {  # <name> [adapter]
  local name=$1 adapter=${2:-}
  local extra=()
  if [[ -n "$adapter" ]]; then
    if [[ ! -d "$adapter" ]]; then log "skip $name: $adapter missing"; return 0; fi
    extra=(--adapter "$adapter")
  fi
  run python eval/predict.py --model $QWEN --four_bit "${extra[@]}" --n 0 --batch $BATCH --out results/preds-$name.jsonl
  run python eval/predict.py --model $QWEN --four_bit "${extra[@]}" --n 0 --batch $BATCH --data data/bfcl/all.jsonl --out results/bfcl-$name.jsonl
}
if has eval; then
  predict_qwen base-7b
  predict_qwen sft-r16 results/sft-r16
  predict_qwen dpo results/dpo
  predict_qwen sft-r8 results/sft-r8
  if [[ -d results/t5-large ]]; then
    run python eval/predict_t5.py --model results/t5-large --bf16 --n 0 --batch 16 --out results/preds-t5-large.jsonl
    run python eval/predict_t5.py --model results/t5-large --bf16 --n 0 --batch 16 --data data/bfcl/all.jsonl --out results/bfcl-t5-large.jsonl
  fi
  if [[ -n "$API_MODEL" ]]; then
    run python eval/predict_api.py --model "$API_MODEL" --n 0 --price_in $PRICE_IN --price_out $PRICE_OUT --out results/preds-$API_MODEL.jsonl
    run python eval/predict_api.py --model "$API_MODEL" --n 0 --price_in $PRICE_IN --price_out $PRICE_OUT --data data/bfcl/all.jsonl --out results/bfcl-$API_MODEL.jsonl
  fi
fi

# ------------------------------------------------------------------ agent benchmark
if has agent; then
  run python eval/run_agent_benchmark.py --backend qwen --model $QWEN --four_bit --out results/agent-base-7b.jsonl
  for m in sft-r16 dpo sft-r8; do
    if [[ -d results/$m ]]; then
      run python eval/run_agent_benchmark.py --backend qwen --model $QWEN --four_bit --adapter results/$m --out results/agent-$m.jsonl
    fi
  done
  if [[ -d results/t5-large ]]; then
    run python eval/run_agent_benchmark.py --backend t5 --model results/t5-large --bf16 --out results/agent-t5-large.jsonl
  fi
  if [[ -n "$API_MODEL" ]]; then
    run python eval/run_agent_benchmark.py --backend api --model "$API_MODEL" --price_in $PRICE_IN --price_out $PRICE_OUT --out results/agent-$API_MODEL.jsonl
  fi
fi

# ------------------------------------------------------------------ tables + plots
if has report; then
  run python eval/score.py results/preds-*.jsonl --csv results/xlam_table.csv --errors results/errors | tee results/xlam_table.txt
  bfcl_csv=()
  if compgen -G "results/bfcl-*.jsonl" > /dev/null; then
    run python eval/score_bfcl.py results/bfcl-*.jsonl --csv results/bfcl_table.csv --errors results/errors | tee results/bfcl_table.txt
    bfcl_csv=(--bfcl results/bfcl_table.csv)
  fi
  if compgen -G "results/agent-*.jsonl" > /dev/null; then
    run python eval/score_agent.py results/agent-*.jsonl --csv results/agent_table.csv | tee results/agent_table.txt
  fi
  run python eval/plot.py --xlam results/xlam_table.csv "${bfcl_csv[@]}" --out results/plots
fi
log "done"
