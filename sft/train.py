# SFT (Supervised Fine-Tuning) with LoRA / QLoRA
# Teaches the model to produce the correct tool call for each query by imitating the correct answers in the training data.

import argparse
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct") 
p.add_argument("--n", type=int, default=50, help="number of training examples (0 = all)")
p.add_argument("--rank", type=int, default=16)        
p.add_argument("--epochs", type=float, default=1)     
p.add_argument("--batch", type=int, default=1)        
p.add_argument("--out", default="results/sft-test")   
p.add_argument("--four_bit", action="store_true", help="load in 4-bit (GPU only)")
p.add_argument("--resume", action="store_true", help="resume from last checkpoint")
args = p.parse_args()

# Data
ds = load_dataset("json", data_files="data/sft_train.jsonl", split="train")
if args.n:
    ds = ds.select(range(args.n))  # keep only the first n examples for quick tests

# Tokenizer 
tok = AutoTokenizer.from_pretrained(args.model)

# Model
if args.four_bit:
    # QLoRA: compress the base model's weights to 4-bit so a 7B model fits on a 24 GB GPU.
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=quant, dtype=torch.bfloat16, device_map="auto"
    )
else:
    # Laptop / CPU: load the small model normally in 32-bit floats.
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)

#  LoRA 

lora = LoraConfig(
    r=args.rank,                 
    lora_alpha=2 * args.rank,     
    lora_dropout=0.05,            
    target_modules="all-linear",  
    task_type="CAUSAL_LM",       
)

# Training settings 
config = SFTConfig(
    output_dir=args.out,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch,
    gradient_accumulation_steps=8,   # add up gradients over 8 steps before updating
    learning_rate=2e-4,              # typical learning rate for LoRA
    max_length=2048,                 # cut examples longer than 2048 tokens
    logging_steps=5,                 # print the loss every 5 steps
    save_steps=100,                  # save a checkpoint every 100 steps 
    save_total_limit=2,              # keep only the 2 most recent checkpoints
    bf16=args.four_bit,              # bfloat16 math on GPU only
    gradient_checkpointing=args.four_bit,  # saves GPU memory by recomputing some values (slightly slower)
    report_to="none",                # don't send logs to external tools (e.g., W&B)
)

# Trainer 
trainer = SFTTrainer(
    model=model,
    args=config,
    train_dataset=ds,
    processing_class=tok,
    peft_config=lora,  # wraps the model with LoRA adapters
)

# Train and save 
trainer.train(resume_from_checkpoint=args.resume or None)  
trainer.save_model(args.out)                                
print("Saved adapter to", args.out)