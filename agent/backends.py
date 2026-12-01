# Model backends for the agent. Every backend takes an xLAM-style example
# {"tools": <json string>, "query": <string>} and returns the model's raw text, built with the
# SAME prompt format used in training and evaluation (data/common.py), so each trained model
# runs under identical conditions.

import os
import sys
import time

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from common import build_prompt, fit_t5_input  # noqa: E402


class QwenBackend:
    """Base Qwen, or Qwen + a LoRA adapter (SFT or DPO)."""

    def __init__(self, model="Qwen/Qwen2.5-0.5B-Instruct", adapter=None, four_bit=False, max_new_tokens=512):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        if four_bit:
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
            self.model = AutoModelForCausalLM.from_pretrained(model, quantization_config=q,
                                                              dtype=torch.bfloat16, device_map="auto")
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32)
            if torch.cuda.is_available():
                self.model = self.model.to("cuda")
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def generate(self, example):
        inputs = self.tok.apply_chat_template(build_prompt(example), add_generation_prompt=True,
                                              return_tensors="pt", return_dict=True).to(self.model.device)
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        n_in = inputs["input_ids"].shape[1]
        return {"text": self.tok.decode(out[0][n_in:], skip_special_tokens=True),
                "latency_s": time.perf_counter() - t0,
                "prompt_tokens": int(n_in), "completion_tokens": int(out.shape[1] - n_in), "cost_usd": 0.0}


class T5Backend:
    """Fine-tuned Flan-T5 checkpoint (folder written by t5/train.py)."""

    def __init__(self, model, max_input=1024, max_new_tokens=256, bf16=False):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model)
        dtype = torch.bfloat16 if bf16 else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model, dtype=dtype).to(self.device).eval()
        self.max_input, self.max_new_tokens = max_input, max_new_tokens

    def generate(self, example):
        text, _, _, _ = fit_t5_input(example, self.tok, self.max_input)
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=self.max_input).to(self.device)
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False)
        return {"text": self.tok.decode(out[0], skip_special_tokens=True),
                "latency_s": time.perf_counter() - t0,
                "prompt_tokens": int(enc["input_ids"].shape[1]), "completion_tokens": int(out.shape[1]),
                "cost_usd": 0.0}


class APIBackend:
    """Any OpenAI-compatible chat API (OpenAI, Gemini's OpenAI endpoint, ...). Key from .env."""

    def __init__(self, model="gpt-4o-mini", base_url=None, api_key_env="OPENAI_API_KEY",
                 price_in=0.0, price_out=0.0, max_tokens=512):
        from openai import OpenAI
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        key = os.environ.get(api_key_env)
        if not key:
            raise SystemExit(f"Set {api_key_env} in .env first")
        self.client = OpenAI(api_key=key, base_url=base_url)
        self.model, self.max_tokens = model, max_tokens
        self.price_in, self.price_out = price_in, price_out

    def generate(self, example):
        for attempt in range(5):
            try:
                t0 = time.perf_counter()
                r = self.client.chat.completions.create(model=self.model, messages=build_prompt(example),
                                                        temperature=0, max_tokens=self.max_tokens)
                break
            except Exception as e:  # rate limit / transient error
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt * 5)
                print(f"  API error {type(e).__name__}; retrying")
        pin = r.usage.prompt_tokens if r.usage else 0
        pout = r.usage.completion_tokens if r.usage else 0
        return {"text": r.choices[0].message.content or "", "latency_s": time.perf_counter() - t0,
                "prompt_tokens": pin, "completion_tokens": pout,
                "cost_usd": (pin * self.price_in + pout * self.price_out) / 1e6}


def add_backend_args(ap):
    ap.add_argument("--backend", choices=["qwen", "t5", "api"], default="qwen")
    ap.add_argument("--model", default=None, help="hub id or checkpoint folder")
    ap.add_argument("--adapter", default=None, help="qwen: LoRA adapter folder (SFT or DPO)")
    ap.add_argument("--four_bit", action="store_true")
    ap.add_argument("--bf16", action="store_true", help="t5: bfloat16 weights")
    ap.add_argument("--base_url", default=None, help="api: OpenAI-compatible endpoint")
    ap.add_argument("--api_key_env", default="OPENAI_API_KEY")
    ap.add_argument("--price_in", type=float, default=0.0, help="api: USD per 1M input tokens")
    ap.add_argument("--price_out", type=float, default=0.0, help="api: USD per 1M output tokens")


def make_backend(a):
    if a.backend == "qwen":
        return QwenBackend(a.model or "Qwen/Qwen2.5-0.5B-Instruct", a.adapter, a.four_bit)
    if a.backend == "t5":
        return T5Backend(a.model or "google/flan-t5-small", bf16=a.bf16)
    return APIBackend(a.model or "gpt-4o-mini", a.base_url, a.api_key_env, a.price_in, a.price_out)
