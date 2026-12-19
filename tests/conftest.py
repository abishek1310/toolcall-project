# Shared setup for the unit tests. Run from the repository root:  python -m pytest tests -q
# The tests need no GPU, no model download and no internet.

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Make the project's folders importable, the same way the scripts do with sys.path.append
for folder in ["data", "agent", "eval"]:
    sys.path.insert(0, os.path.join(ROOT, folder))

# agent/tools.py creates the web-search client when it is imported, and that client needs some key.
# The tests never call web search, so a placeholder is enough.
os.environ.setdefault("TAVILY_API_KEY", "test-placeholder")


def load_functions(relative_path, stop_marker):
    """Load the functions of a script without running its main part.

    eval/error_analysis.py runs on sys.argv and writes results/error_analysis.md when imported,
    so we only execute the code above `stop_marker` (the function definitions)."""
    source = open(os.path.join(ROOT, relative_path), encoding="utf-8").read()
    namespace = {"__name__": "loaded_for_tests"}
    exec(compile(source.split(stop_marker)[0], relative_path, "exec"), namespace)
    return namespace
