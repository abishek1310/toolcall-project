# Tests for data/common.py: the prompt and answer format shared by training and evaluation.

import json

from common import build_answer, build_prompt

EXAMPLE = {
    "query": "What is the weather in Paris?",
    "tools": json.dumps([{"name": "get_weather", "description": "Current weather.",
                          "parameters": {"city": {"type": "str", "description": "City name."}}}]),
    "answers": '[{"name": "get_weather", "arguments": {"city": "Paris"}}]',
}


def test_prompt_has_system_and_user_messages():
    messages = build_prompt(EXAMPLE)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[1]["content"] == EXAMPLE["query"]


def test_system_prompt_lists_the_tools_and_the_answer_format():
    system = build_prompt(EXAMPLE)[0]["content"]
    assert "get_weather" in system            # the tool definitions are included
    assert "JSON list of tool calls" in system  # the model is told how to answer


def test_answer_is_normalized_json():
    # The answer is re-serialized, so spacing in the dataset does not matter
    messy = dict(EXAMPLE, answers='[ {"name":"get_weather",  "arguments":{"city":"Paris"}} ]')
    assert build_answer(messy) == build_answer(EXAMPLE)
    assert json.loads(build_answer(EXAMPLE)) == [{"name": "get_weather", "arguments": {"city": "Paris"}}]
