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