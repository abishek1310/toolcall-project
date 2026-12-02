mkdir -p dpo
cat > dpo/train.py << 'EOF'
# DPO (Direct Preference Optimization) with LoRA / QLoRA

import argparse
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
p.add_argument("--n", type=int, default=16, help="number of training pairs (0 = all)")
p.add_argument("--rank", type=int, default=16)        # same LoRA rank as SFT
p.add_argument("--epochs", type=float, default=1)
p.add_argument("--batch", type=int, default=1)        # pairs per step on the device
p.add_argument("--accum", type=int, default=8)        # gradient accumulation steps
p.add_argument("--lr", type=float, default=5e-6)      # DPO uses a lower learning rate than SFT
p.add_argument("--beta", type=float, default=0.1)     
p.add_argument("--out", default="results/dpo-test")
p.add_argument("--four_bit", action="store_true", help="load in 4-bit (GPU only)")
p.add_argument("--resume", action="store_true", help="resume from last checkpoint")
args = p.parse_args()

# Each row: "prompt" (system + user), "chosen" (correct call), "rejected" (corrupted call)
ds = load_dataset("json", data_files="data/dpo_train.jsonl", split="train")
if args.n:
    ds = ds.select(range(args.n))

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

# Same LoRA settings as SFT
lora = LoraConfig(
    r=args.rank,
    lora_alpha=2 * args.rank,
    lora_dropout=0.05,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

config = DPOConfig(
    output_dir=args.out,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch,
    gradient_accumulation_steps=args.accum,
    learning_rate=args.lr,
    beta=args.beta,
    max_length=2048,
    logging_steps=5,
    save_steps=50,                  # DPO steps are slower so it will save more often
    save_total_limit=2,
    bf16=args.four_bit,
    gradient_checkpointing=args.four_bit,
    report_to="none",
)

# With peft_config the base model with the adapter switched off is the reference model
trainer = DPOTrainer(
    model=model,
    args=config,
    train_dataset=ds,
    processing_class=tok,
    peft_config=lora,
)

trainer.train(resume_from_checkpoint=args.resume or None)
trainer.save_model(args.out)
print("Saved adapter to", args.out)
EOF
ls dpo