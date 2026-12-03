# The agent loop, built with LangGraph:
import argparse
import json
import sys
import time
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

sys.path.append("agent")
from tools import run_tool

MAX_STEPS = 4


def parse_calls(text):
    """Same rules as eval/score.py: text -> list of calls, or None if invalid."""
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        calls = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(calls, dict):
        calls = [calls]
    if not isinstance(calls, list) or not all(isinstance(c, dict) for c in calls):
        return None
    return calls


def make_query(question, results):
    """The question, plus the tool results so far """
    if not results:
        return question
    lines = "\n".join(f"- {r['call'].get('name')}({json.dumps(r['call'].get('arguments', {}))}) -> {r['output']}"
                      for r in results)
    return (f"{question}\n\nTool results so far:\n{lines}\n\n"
            "If more tool calls are needed, reply with them. If the results are enough, reply with [].")


class State(TypedDict):
    question: str
    results: list     
    pending: list     
    steps: int
    invalid: int      
    answer: str


def build_agent(tool_caller, answerer):
    """tool_caller(query) -> text;  answerer(question, results) -> text"""

    def decide(state):
        query = make_query(state["question"], state["results"])
        calls = parse_calls(tool_caller(query))
        invalid = state["invalid"]
        if calls is None:  
            invalid += 1
            calls = parse_calls(tool_caller(query + "\nYour last reply was not valid JSON. Reply with ONLY a JSON list."))
            if calls is None:
                invalid += 1
                calls = []
        done = {json.dumps(r["call"], sort_keys=True) for r in state["results"]}
        new = [c for c in calls if json.dumps(c, sort_keys=True) not in done]  # loop detection
        return {"pending": new, "steps": state["steps"] + 1, "invalid": invalid}

    def act(state):
        new_results = [{"call": c, "output": run_tool(c.get("name"), c.get("arguments"))} for c in state["pending"]]
        return {"results": state["results"] + new_results, "pending": []}

    def answer(state):
        return {"answer": answerer(state["question"], state["results"]).strip()}

    def route(state):
        if state["pending"] and state["steps"] <= MAX_STEPS:
            return "act"
        return "answer"

    g = StateGraph(State)
    g.add_node("decide", decide)
    g.add_node("act", act)
    g.add_node("answer", answer)
    g.add_edge(START, "decide")
    g.add_conditional_edges("decide", route, {"act": "act", "answer": "answer"})
    g.add_edge("act", "decide")
    g.add_edge("answer", END)
    return g.compile()


def run_task(agent, question):
    """Run one task and return the answer plus statistics."""
    start = time.time()
    state = agent.invoke({"question": question, "results": [], "pending": [],
                          "steps": 0, "invalid": 0, "answer": ""}, {"recursion_limit": 25})
    return {
        "answer": state["answer"],
        "steps": state["steps"],
        "tool_calls": len(state["results"]),
        "tool_errors": sum(r["output"].startswith("Error") for r in state["results"]),
        "invalid": state["invalid"],
        "seconds": round(time.time() - start, 1),
        "calls": [r["call"] for r in state["results"]],
    }


if __name__ == "__main__":
    from models import Qwen

    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--adapter", default=None)
    p.add_argument("--four_bit", action="store_true")
    p.add_argument("--question", default="What is (25 * 4) / 2?")
    args = p.parse_args()

    qwen = Qwen(args.model, adapter=args.adapter, four_bit=args.four_bit)
    agent = build_agent(qwen.tool_call, qwen.answer)
    print(json.dumps(run_task(agent, args.question), indent=2))