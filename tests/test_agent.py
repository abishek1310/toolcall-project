# Tests for the LangGraph agent loop (agent/agent.py), using fake models instead of Qwen,
# so they check the loop itself: running tools, retrying invalid output, stopping on loops.

import json

from agent import MAX_STEPS, build_agent, make_query, run_task


def fake_answerer(question, results):
    # Returns the last tool output as the final answer
    return results[-1]["output"] if results else "no tools used"


def run(replies):
    """Run the agent with a tool-calling model that gives these replies in order."""
    replies = list(replies)
    seen_queries = []

    def tool_caller(query):
        seen_queries.append(query)
        return replies.pop(0) if replies else "[]"

    result = run_task(build_agent(tool_caller, fake_answerer), "What is 6 * 7?")
    return result, seen_queries


def test_one_tool_call_then_stop():
    result, queries = run(['[{"name": "calculator", "arguments": {"expression": "6 * 7"}}]', "[]"])
    assert result["answer"] == "42"
    assert result["tool_calls"] == 1
    assert result["steps"] == 2
    assert "Tool results so far" in queries[1]  # the second step sees the first tool result


def test_invalid_output_is_retried_once():
    result, queries = run(["not json", '[{"name": "calculator", "arguments": {"expression": "6 * 7"}}]', "[]"])
    assert result["invalid"] == 1
    assert "not valid JSON" in queries[1]  # the retry tells the model what went wrong
    assert result["answer"] == "42"


def test_repeated_calls_are_not_run_again():
    call = '[{"name": "calculator", "arguments": {"expression": "6 * 7"}}]'
    result, _ = run([call, call, call])
    assert result["tool_calls"] == 1  # loop detection skips the duplicate call


def test_step_limit():
    # A model that keeps asking for new calculations must still stop
    replies = [json.dumps([{"name": "calculator", "arguments": {"expression": f"{i} + 1"}}]) for i in range(20)]
    result, _ = run(replies)
    assert result["steps"] <= MAX_STEPS + 1
    assert result["tool_calls"] <= MAX_STEPS


def test_make_query_without_and_with_results():
    assert make_query("Q?", []) == "Q?"
    text = make_query("Q?", [{"call": {"name": "calculator", "arguments": {"expression": "1+1"}}, "output": "2"}])
    assert "calculator" in text and "-> 2" in text
