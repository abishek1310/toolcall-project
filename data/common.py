import json

SYSTEM_TEMPLATE = (
    "You are a function-calling assistant. You have access to these tools:\n"
    "{tools}\n\n"
    "Reply with ONLY a JSON list of tool calls, like "
    '[{{"name": "tool_name", "arguments": {{"arg": "value"}}}}]. '
    "No other text."
)


def build_prompt(example):
    tools = json.loads(example["tools"])
    return [
        {"role": "system", "content": SYSTEM_TEMPLATE.format(tools=json.dumps(tools))},
        {"role": "user", "content": example["query"]},
    ]


def build_answer(example):
    return json.dumps(json.loads(example["answers"]))


# ---------------------------------------------------------------------------
# Flan-T5 (Approach 3) helpers
# ---------------------------------------------------------------------------

# Characters missing from the T5 SentencePiece vocabulary. Without them T5
# turns them into <unk> and can never produce valid JSON ("{" and "}" are
# missing). t5/train.py adds them with tok.add_tokens(T5_EXTRA_TOKENS) (they
# fit in Flan-T5's spare embedding rows, no resize) and saves the tokenizer
# next to the checkpoint.
T5_EXTRA_TOKENS = ["{", "}", "<", "~", "^", "\\", "`"]

# How far tool/parameter descriptions are shortened (in characters) when an
# input does not fit; tried in this order. None = no truncation.
T5_DESC_LIMITS = [None, 200, 100, 50, 0]


def _shorten(text, limit):
    if limit is None or not isinstance(text, str) or len(text) <= limit:
        return text
    return text[:limit].rstrip() + ("..." if limit else "")


def build_t5_input(example, desc_limit=None):
    """Same instruction text as the SFT/DPO system prompt, then the query.
    desc_limit shortens every tool and parameter description."""
    tools = json.loads(example["tools"])
    if desc_limit is not None:
        for t in tools:
            t["description"] = _shorten(t.get("description", ""), desc_limit)
            for spec in (t.get("parameters") or {}).values():
                if isinstance(spec, dict) and "description" in spec:
                    spec["description"] = _shorten(spec["description"], desc_limit)
    return SYSTEM_TEMPLATE.format(tools=json.dumps(tools)) + "\n\nUser query: " + example["query"]


def fit_t5_input(example, tok, max_len):
    """Return (text, n_tokens, desc_limit_used, fits). Tries progressively
    shorter descriptions until the input fits in max_len tokens.
    format_t5.py and predict_t5.py both use this, so training and evaluation
    inputs are built the same way."""
    for limit in T5_DESC_LIMITS:
        text = build_t5_input(example, limit)
        n = len(tok(text).input_ids)
        if n <= max_len:
            return text, n, limit, True
    return text, n, limit, False