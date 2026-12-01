# The agent's real tools, described in the same xLAM format the models were trained on
# ({name, description, parameters: {arg: {description, type, default}}}).

import ast
import json
import math
import operator
import subprocess
import sys
import urllib.parse
import urllib.request

TOOL_SPECS = [
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression. Supports + - * / // % **, parentheses, and math "
                       "functions such as sqrt, log, exp, sin, cos, floor, ceil, round, abs, pi, e.",
        "parameters": {"expression": {"description": "The expression, e.g. '(3.75 * 17) - 100'", "type": "str"}},
    },
    {
        "name": "python_exec",
        "description": "Run a short Python 3 program and return what it prints. Use print() for the result. "
                       "Standard library only, no network or file access, 10 second limit.",
        "parameters": {"code": {"description": "Python source code", "type": "str"}},
    },
    {
        "name": "web_search",
        "description": "Search Wikipedia and return the introduction of the best matching articles.",
        "parameters": {
            "query": {"description": "Search terms", "type": "str"},
            "max_results": {"description": "Number of articles to return", "type": "int, optional", "default": 2},
        },
    },
    {
        "name": "final_answer",
        "description": "Give the final answer to the user's task. Call this once you know the answer.",
        "parameters": {"answer": {"description": "The final answer", "type": "str"}},
    },
]

# ------------------------------------------------------------------ calculator
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {k: getattr(math, k) for k in ["sqrt", "log", "log10", "log2", "exp", "sin", "cos", "tan",
                                        "floor", "ceil", "factorial", "gcd", "radians", "degrees"]}
_FUNCS.update({"round": round, "abs": abs, "min": min, "max": max, "pow": pow})
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"unsupported expression: {ast.dump(node)[:80]}")


def calculator(expression):
    expr = str(expression).replace("^", "**").replace(",", "")
    value = _eval(ast.parse(expr, mode="eval"))
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    return str(round(value, 10) if isinstance(value, float) else value)


# ----------------------------------------------------------------- python_exec
def python_exec(code):
    """Runs code in a separate, isolated Python process with a timeout.
    NOTE: this is a convenience sandbox for a course benchmark, not a security boundary."""
    try:
        r = subprocess.run([sys.executable, "-I", "-c", str(code)], capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        return "Error: timed out after 10 s"
    out = (r.stdout or "") + (("\nError: " + r.stderr.strip().splitlines()[-1]) if r.returncode else "")
    return out.strip()[:2000] or "(no output; use print())"


# ------------------------------------------------------------------ web_search
_UA = {"User-Agent": "toolcall-course-agent/0.1 (research benchmark)"}


def _get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=_UA), timeout=15) as r:
        return json.loads(r.read().decode())


def web_search(query, max_results=2):
    api = "https://en.wikipedia.org/w/api.php?"
    hits = _get(api + urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query,
                                               "srlimit": int(max_results), "format": "json"}))
    titles = [h["title"] for h in hits.get("query", {}).get("search", [])]
    if not titles:
        return "No results."
    pages = _get(api + urllib.parse.urlencode({"action": "query", "prop": "extracts", "exintro": 1,
                                                "explaintext": 1, "redirects": 1, "titles": "|".join(titles),
                                                "format": "json"}))["query"]["pages"]
    out = [f"{p['title']}: {p.get('extract', '').strip()[:700]}" for p in pages.values()]
    return "\n\n".join(out)


def final_answer(answer):
    return str(answer)


TOOLS = {"calculator": calculator, "python_exec": python_exec, "web_search": web_search, "final_answer": final_answer}
