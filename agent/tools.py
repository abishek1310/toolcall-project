# The agent's three tools, described in the SAME format as the xLAM training data,
# so the trained models see tools exactly the way they learned them.
#   web_search   - searches the web with Tavily
#   calculator   - evaluates a math expression safely
#   python_exec  - runs a short Python snippet and returns what it prints

import ast
import operator
import os
import subprocess
import sys
import tempfile

from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv() 

#  Tool descriptions 
TOOLS = [
    {
        "name": "web_search",
        "description": "Search the web and return short summaries of the top results.",
        "parameters": {"query": {"description": "The search query.", "type": "str"}},
    },
    {
        "name": "calculator",
        "description": "Evaluate a math expression, e.g. '(25 * 4) / 2'. Supports + - * / // % ** and parentheses.",
        "parameters": {"expression": {"description": "The math expression to evaluate.", "type": "str"}},
    },
    {
        "name": "python_exec",
        "description": "Run a short Python snippet and return everything it prints.",
        "parameters": {"code": {"description": "Python code to run. Use print() to show results.", "type": "str"}},
    },
]

#  Tool 1: web search 
_tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


def web_search(query):
    results = _tavily.search(query, max_results=3)["results"]
    text = "\n".join(f"- {r['title']}: {r['content']}" for r in results)
    return text[:1500]  


#  Tool 2: calculator 
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _evaluate(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large (max 1000)")  # e.g. 9**9**9 would hang
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_evaluate(node.operand))
    raise ValueError("only numbers and + - * / // % ** are allowed")


def calculator(expression):
    return str(_evaluate(ast.parse(expression, mode="eval").body))


#  Tool 3: Python execution 
# The code comes from a model, so it runs with limits:
#   - isolated Python (-I): ignores PYTHON* variables and the current folder's modules
#   - an empty temporary folder as its working directory, deleted afterwards
#   - no inherited environment variables, so API keys (e.g. TAVILY_API_KEY) are not visible
#   - on Linux/macOS: at most 10 s of CPU, 1 GB of memory, 10 MB per written file
#     (limits the OS does not support are skipped; macOS has no memory limit)
#   - 10 s wall-clock timeout
# This is not a full sandbox (the code can still read other files and use the network);
# for untrusted use, run the agent inside a container.
_TIMEOUT = 10

# Runs first in the child process: set the limits, then run the model's code (passed as argv[1]).
# Limits are set inside the child rather than with preexec_fn, which is unsafe when the
# parent process has threads (PyTorch does).
_RUNNER = f"""
import os, sys
if os.name == "posix":
    import resource
    for limit, value in ((resource.RLIMIT_CPU, {_TIMEOUT}), (resource.RLIMIT_AS, 2**30),
                         (resource.RLIMIT_FSIZE, 10 * 2**20)):
        try:
            resource.setrlimit(limit, (value, value))
        except (ValueError, OSError):
            pass  # this OS does not support the limit (macOS rejects RLIMIT_AS); skip it
code = sys.argv.pop(1)
del sys, os
exec(compile(code, "<code>", "exec"), {{"__name__": "__main__"}})
"""


def python_exec(code):
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT") if k in os.environ}  # SYSTEMROOT: needed on Windows
    env["OPENBLAS_NUM_THREADS"] = env["OMP_NUM_THREADS"] = "1"  # keeps numpy within the memory limit
    with tempfile.TemporaryDirectory() as workdir:
        try:
            out = subprocess.run(
                [sys.executable, "-I", "-c", _RUNNER, code], capture_output=True, text=True,
                timeout=_TIMEOUT, cwd=workdir, env=env,
            )
        except subprocess.TimeoutExpired:
            return f"Error: the code ran longer than {_TIMEOUT} seconds."
    return (out.stdout + out.stderr).strip()[:1500] or "(no output)"


FUNCTIONS = {"web_search": web_search, "calculator": calculator, "python_exec": python_exec}


def run_tool(name, arguments):
    """Check the call is valid, run it, and always return text (errors included)."""
    if name not in FUNCTIONS:
        return f"Error: unknown tool '{name}'."
    spec = next(t for t in TOOLS if t["name"] == name)
    if not isinstance(arguments, dict):
        return "Error: arguments must be a JSON object."
    missing = [k for k in spec["parameters"] if k not in arguments]
    if missing:
        return f"Error: missing argument(s): {', '.join(missing)}."
    try:
        return FUNCTIONS[name](**{k: str(arguments[k]) for k in spec["parameters"]})
    except Exception as e:  
        return f"Error: {e}"