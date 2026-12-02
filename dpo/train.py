# DPO (Direct Preference Optimization) with LoRA / QLoRA, plus an SFT anchor
# Trains the model to prefer the correct tool call ("chosen") over a corrupted one ("rejected").
# Trained from the BASE model (not on top of SFT), so it stays a separate approach.

import argparse
import json
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

#  Command-line settings 
p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
p.add_argument("--n", type=int, default=16, help="number of training pairs (0 = all)")
p.add_argument("--rank", type=int, default=16)        # same LoRA rank as SFT
p.add_argument("--epochs", type=float, default=1)
p.add_argument("--batch", type=int, default=1)        # pairs per step on the device
p.add_argument("--accum", type=int, default=8)        # gradient accumulation steps
p.add_argument("--lr", type=float, default=5e-6)      # low learning rate, standard for DPO
p.add_argument("--beta", type=float, default=0.1)     # strength of preference for chosen over rejected
p.add_argument("--sft_weight", type=float, default=1.0, help="weight of the SFT anchor (0 = plain DPO)")
p.add_argument("--out", default="results/dpo-test")
p.add_argument("--four_bit", action="store_true", help="load in 4-bit (GPU only)")
p.add_argument("--resume", action="store_true", help="resume from last checkpoint")
args = p.parse_args()

#  Data 
# Each row: "prompt" (system + user), "chosen" (correct call), "rejected" (corrupted call)
ds = load_dataset("json", data_files="data/dpo_train.jsonl", split="train")
if args.n:
    ds = ds.select(range(args.n))

# Tokenizer and model 
tok = AutoTokenizer.from_pretrained(args.model)

if args.four_bit:
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=quant, dtype=torch.bfloat16, device_map="auto"
    )
else:
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)

# LoRA (same settings as SFT) 
lora = LoraConfig(
    r=args.rank,
    lora_alpha=2 * args.rank,
    lora_dropout=0.05,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

# Loss: DPO + SFT anchor 
if args.sft_weight > 0:
    loss_type = ["sigmoid", "sft"]             # "sigmoid" = standard DPO loss, "sft" = NLL on chosen
    loss_weights = [1.0, args.sft_weight]
else:
    loss_type = ["sigmoid"]                    # plain DPO (the first, collapsed run)
    loss_weights = [1.0]

# DPO training settings 
config = DPOConfig(
    output_dir=args.out,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch,
    gradient_accumulation_steps=args.accum,
    learning_rate=args.lr,
    beta=args.beta,
    loss_type=loss_type,
    loss_weights=loss_weights,
    max_length=2048,
    logging_steps=5,
    save_steps=50,                  # DPO steps are slower, so save more often
    save_total_limit=2,
    bf16=args.four_bit,
    gradient_checkpointing=args.four_bit,
    report_to="none",
)

# With peft_config, the base model with the adapter switched off is the reference model
trainer = DPOTrainer(
    model=model,
    args=config,
    train_dataset=ds,
    processing_class=tok,
    peft_config=lora,
)

# Train, save, and record metrics
result = trainer.train(resume_from_checkpoint=args.resume or None)
trainer.save_model(args.out)
metrics = dict(result.metrics, n_examples=len(ds), steps=trainer.state.global_step)
with open(f"{args.out}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("Saved adapter and metrics to", args.out)