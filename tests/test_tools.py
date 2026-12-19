# Tests for agent/tools.py: the calculator, the Python tool and the argument checks.
# Web search is not tested here because it needs an API key and the internet.

from tools import TOOLS, calculator, python_exec, run_tool


def test_tool_descriptions_use_the_training_format():
    names = {t["name"] for t in TOOLS}
    assert names == {"web_search", "calculator", "python_exec"}
    for tool in TOOLS:
        assert set(tool) == {"name", "description", "parameters"}


def test_calculator_basic_math():
    assert calculator("347 * 29") == "10063"
    assert calculator("(1250 - 375) / 25") == "35.0"
    assert calculator("2 ** 20") == "1048576"
    assert calculator("-(3 + 4) % 5") == "3"


def test_calculator_rejects_unsafe_input():
    for expression in ["__import__('os').system('ls')", "abs(-3)", "9 ** 9 ** 9"]:
        result = run_tool("calculator", {"expression": expression})
        assert result.startswith("Error")


def test_python_exec_returns_printed_output():
    assert python_exec("print(sum(range(1, 11)))") == "55"
    assert python_exec("x = 1") == "(no output)"


def test_python_exec_hides_api_keys():
    # The model's code must not see the parent's environment variables
    assert python_exec("import os; print(os.environ.get('TAVILY_API_KEY'))") == "None"


def test_run_tool_checks_the_call():
    assert run_tool("send_email", {"to": "x"}).startswith("Error: unknown tool")
    assert run_tool("calculator", "2 + 2").startswith("Error: arguments must be")
    assert run_tool("calculator", {}).startswith("Error: missing argument")
    assert run_tool("calculator", {"expression": "2 + 2"}) == "4"
