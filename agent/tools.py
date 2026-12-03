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
        return _OPS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_evaluate(node.operand))
    raise ValueError("only numbers and + - * / // % ** are allowed")


def calculator(expression):
    return str(_evaluate(ast.parse(expression, mode="eval").body))


#  Tool 3: Python execution 
def python_exec(code):
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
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