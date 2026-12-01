# LangGraph tool-calling agent. Any backend (base / SFT / DPO Qwen, Flan-T5, API model) plugs in
# as the "decide" step, so every model runs under identical conditions.
#
#        +--------+   valid calls   +-----+
#  ----> | decide | --------------> | act | ---> (final_answer called) ---> END
#        +--------+ <-------------- +-----+
#          |   ^   bad JSON: retry          (step limit / repeated call loop ---> END)
#          +---+
#
# Each step the model sees the single-turn format it was trained on: system prompt with the
# tools, and a user message holding the task plus a summary of the steps so far.
#
# Reliability checks
#   - output must parse as a JSON list of {"name", "arguments"}; otherwise retry (max_retries)
#   - argument validation: tool exists, required args present, no unknown args, types coerced
#     (e.g. "3" -> 3 for an int arg); problems are returned to the model as the tool result
#   - final_answer together with other calls is ignored (the model hasn't seen their results yet)
#   - step limit (max_steps model calls) and loop detection (same call made 3 times)

import json
import os
import sys
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
from score import parse_output  # noqa: E402

from tools import TOOL_SPECS, TOOLS  # noqa: E402

MAX_RESULT_CHARS = 600   # tool output kept in the prompt
HISTORY_STEPS = 4        # most recent steps shown to the model (keeps Flan-T5 inside 1024 tokens)


class State(TypedDict, total=False):
    task: str
    history: list          # [{"call": {...}, "result": str}]
    pending: list          # validated calls waiting to run
    note: str              # feedback for the next model call (e.g. "invalid JSON")
    steps: int             # model calls made
    retries: int           # consecutive invalid outputs
    call_counts: dict
    final_answer: Any
    stop_reason: str
    stats: dict            # invalid_outputs, validation_errors, tool_calls, tokens, latency, cost
    trace: list            # raw model outputs, for error analysis


def _type_ok(value, xlam_type):
    """Coerce value to the xLAM type string ("int", "float", "str", "bool", "int, optional", ...)."""
    t = str(xlam_type).split(",")[0].strip().lower()
    try:
        if t == "int":
            if isinstance(value, bool) or float(value) != int(float(value)):
                raise ValueError
            return int(float(value)), True
        if t == "float":
            return float(value), True
        if t == "bool":
            if isinstance(value, bool):
                return value, True
            if str(value).lower() in ("true", "false"):
                return str(value).lower() == "true", True
            raise ValueError
        if t == "str":
            return value if isinstance(value, str) else json.dumps(value), True
    except (TypeError, ValueError):
        return None, False
    return value, True


def validate(call, specs):
    """Return (fixed_call, None) or (None, error message)."""
    name = call.get("name")
    if name not in specs:
        return None, f"unknown tool '{name}'. Available: {sorted(specs)}"
    args = call.get("arguments", {})
    if not isinstance(args, dict):
        return None, "arguments must be a JSON object"
    params = specs[name]["parameters"]
    unknown = [k for k in args if k not in params]
    if unknown:
        return None, f"unknown argument(s) {unknown} for {name}; expected {list(params)}"
    fixed = {}
    for k, spec in params.items():
        optional = "optional" in str(spec.get("type", ""))
        if k not in args:
            if not optional:
                return None, f"missing required argument '{k}' for {name}"
            continue
        v, ok = _type_ok(args[k], spec.get("type", "str"))
        if not ok:
            return None, f"argument '{k}' of {name} should be {spec.get('type')}, got {args[k]!r}"
        fixed[k] = v
    return {"name": name, "arguments": fixed}, None


def build_agent(backend, max_steps=8, max_retries=2, tool_specs=TOOL_SPECS, tools=TOOLS):
    specs = {t["name"]: t for t in tool_specs}
    tools_json = json.dumps(tool_specs)

    def make_query(state):
        q = f"Task: {state['task']}\n"
        hist = state.get("history", [])[-HISTORY_STEPS:]
        if hist:
            q += "\nSteps so far:\n"
            for i, h in enumerate(hist, 1):
                q += f"{i}. {json.dumps(h['call'])} -> {h['result'][:MAX_RESULT_CHARS]}\n"
        if state.get("note"):
            q += f"\nNote: {state['note']}\n"
        q += "\nCall the next tool. When you know the answer, call final_answer."
        return q

    def decide(state):
        stats = dict(state["stats"])
        out = backend.generate({"tools": tools_json, "query": make_query(state)})
        for k in ("prompt_tokens", "completion_tokens", "latency_s", "cost_usd"):
            stats[k] = stats.get(k, 0) + out.get(k, 0)
        trace = state.get("trace", []) + [out["text"]]
        upd = {"steps": state["steps"] + 1, "stats": stats, "trace": trace, "note": ""}

        calls, err = parse_output(out["text"])
        if calls is None or not calls:
            stats["invalid_outputs"] = stats.get("invalid_outputs", 0) + 1
            upd.update(retries=state["retries"] + 1, pending=[],
                       note="Your last reply was not a JSON list of tool calls. Reply with ONLY a JSON list.")
            return upd

        # final_answer is only accepted when it is the only call
        if len(calls) > 1 and any(c.get("name") == "final_answer" for c in calls):
            calls = [c for c in calls if c.get("name") != "final_answer"]
            stats["premature_final"] = stats.get("premature_final", 0) + 1

        pending, history = [], list(state.get("history", []))
        for c in calls:
            fixed, verr = validate(c, specs)
            if verr:
                stats["validation_errors"] = stats.get("validation_errors", 0) + 1
                history.append({"call": c, "result": "Error: " + verr})
            else:
                pending.append(fixed)
        upd.update(retries=0, pending=pending, history=history)
        return upd

    def act(state):
        stats = dict(state["stats"])
        history = list(state.get("history", []))
        counts = dict(state.get("call_counts", {}))
        upd = {}
        for c in state["pending"]:
            if c["name"] == "final_answer":
                upd.update(final_answer=c["arguments"].get("answer"), stop_reason="answered")
                break
            key = json.dumps(c, sort_keys=True)
            counts[key] = counts.get(key, 0) + 1
            stats["tool_calls"] = stats.get("tool_calls", 0) + 1
            stats.setdefault("tools_used", []).append(c["name"])
            try:
                result = str(tools[c["name"]](**c["arguments"]))
            except Exception as e:  # tool errors go back to the model
                stats["tool_errors"] = stats.get("tool_errors", 0) + 1
                result = f"Error: {type(e).__name__}: {e}"
            history.append({"call": c, "result": result})
            if counts[key] >= 3:
                upd["stop_reason"] = "loop"
                break
        upd.update(history=history, call_counts=counts, stats=stats, pending=[])
        return upd

    def after_decide(state):
        if state["retries"] > max_retries:
            return "stop_invalid"
        if state.get("pending"):
            return "act"
        if state["steps"] >= max_steps:
            return "stop_steps"
        return "decide"

    def after_act(state):
        if state.get("stop_reason"):
            return END
        if state["steps"] >= max_steps:
            return "stop_steps"
        return "decide"

    g = StateGraph(State)
    g.add_node("decide", decide)
    g.add_node("act", act)
    g.add_node("stop_invalid", lambda s: {"stop_reason": "invalid_output"})
    g.add_node("stop_steps", lambda s: {"stop_reason": "step_limit"})
    g.add_edge(START, "decide")
    g.add_conditional_edges("decide", after_decide, ["act", "decide", "stop_invalid", "stop_steps"])
    g.add_conditional_edges("act", after_act, ["decide", "stop_steps", END])
    g.add_edge("stop_invalid", END)
    g.add_edge("stop_steps", END)
    return g.compile()


def run_task(agent, task, max_steps=8):
    init = {"task": task, "history": [], "pending": [], "note": "", "steps": 0, "retries": 0,
            "call_counts": {}, "final_answer": None, "stop_reason": "", "stats": {}, "trace": []}
    # each decide/act pair is 2 graph steps; leave room for retries
    return agent.invoke(init, {"recursion_limit": 4 * max_steps + 10})
