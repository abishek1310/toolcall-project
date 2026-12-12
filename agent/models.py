
import json
import sys

import torch
from peft import PeftModel
from transformers import (AutoModelForCausalLM, AutoModelForSeq2SeqLM,
                          AutoTokenizer, BitsAndBytesConfig)

sys.path.append("data")
from common import build_prompt  # same prompt format the Qwen models were trained on
from tools import TOOLS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ANSWER_SYSTEM = "Answer the question using the tool results. Reply with only the final answer, as short as possible."


def results_text(results):
    """Tool results as readable lines"""
    return "\n".join(f"- {r['call'].get('name')}({json.dumps(r['call'].get('arguments', {}))}) -> {r['output']}"
                     for r in results) or "(no tool results)"


class Qwen:
    """Qwen 7B, optionally with a trained LoRA adapter."""

    def __init__(self, model_name, adapter=None, four_bit=True):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        if four_bit:
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, quantization_config=quant, dtype=torch.bfloat16, device_map="auto")
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
        self.has_adapter = adapter is not None
        if adapter:
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def _generate(self, messages, max_new_tokens):
        inputs = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def tool_call(self, query):
        messages = build_prompt({"tools": json.dumps(TOOLS), "query": query})
        return self._generate(messages, 256)

    def answer(self, question, results):
        messages = [{"role": "system", "content": ANSWER_SYSTEM},
                    {"role": "user", "content": f"Question: {question}\n\nTool results:\n{results_text(results)}"}]
        if self.has_adapter:
            with self.model.disable_adapter():  # always answer with the BASE model, for fairness
                return self._generate(messages, 64)
        return self._generate(messages, 64)


class T5:
    """Trained Flan-T5 model"""

    def __init__(self, path):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path).to(DEVICE)
        self.model.eval()

    def tool_call(self, query):
        # Same input format as data/format_t5.py
        tools = json.dumps(TOOLS, separators=(",", ":"))
        text = f"Tools: {tools}\nQuery: {query}\nAnswer with a JSON list of tool calls."
        inputs = self.tok(text, max_length=1024, truncation=True, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=256, do_sample=False)
        return self.tok.decode(out[0], skip_special_tokens=True)