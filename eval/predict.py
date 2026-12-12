# Prediction script: runs a model on test examples and saves its outputs.
# Works for the base model (no training) or a model with a trained LoRA adapter.

import argparse
import json
import sys
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.append("data")
from common import build_prompt, build_answer

# Command-line settings 
p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")              
p.add_argument("--adapter", default=None, help="path to a trained LoRA adapter")  
p.add_argument("--n", type=int, default=20, help="number of test examples (0 = all)")
p.add_argument("--out", default="results/preds-base.jsonl")                  
p.add_argument("--four_bit", action="store_true")                           
args = p.parse_args()

# Test data 
test = load_dataset("json", data_files="data/test.jsonl", split="train")
if args.n:
    test = test.select(range(args.n)) 

#  Model 
tok = AutoTokenizer.from_pretrained(args.model)
if args.four_bit:
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=quant, dtype=torch.bfloat16, device_map="auto"
    )
else:
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)

# If an adapter is given, attach the trained LoRA weights on top of the base model
if args.adapter:
    model = PeftModel.from_pretrained(model, args.adapter)
model.eval()  # evaluation mode (turns off dropout)

# Generate predictions 
with open(args.out, "w", encoding="utf-8") as f:
    for i, ex in enumerate(test):
        # Build the same prompt used in training, then convert it to token IDs
        inputs = tok.apply_chat_template(
            build_prompt(ex), add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(model.device)

        # Generate the answer; do_sample=False = always pick the most likely token 
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256, do_sample=False)

        # Keep only the newly generated tokens and converts to text
        pred = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        # Save the model's prediction next to the correct answer
        f.write(json.dumps({"id": ex["id"], "prediction": pred, "answer": build_answer(ex)}) + "\n")
        print(f"{i + 1}/{len(test)}")

print("Saved predictions to", args.out)