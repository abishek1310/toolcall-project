# Tests for the evaluation code: eval/error_analysis.py (error types, P/R/F1)
# and eval/score.py (the headline metrics, run as a script on a small file).

import json
import os
import subprocess
import sys

from conftest import ROOT, load_functions

ea = load_functions("eval/error_analysis.py", "#  Run on every file")
GOLD = [{"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}]


def calls(text):
    return ea["parse_calls"](text)


def test_parse_calls_accepts_lists_single_objects_and_code_fences():
    assert calls('[{"name": "a", "arguments": {}}]') == [{"name": "a", "arguments": {}}]
    assert calls('{"name": "a", "arguments": {}}') == [{"name": "a", "arguments": {}}]  # one call, no list
    assert calls('```json\n[{"name": "a"}]\n```') == [{"name": "a"}]


def test_parse_calls_rejects_invalid_output():
    assert calls("[{'name': 'a'}]") is None   # Python-style quotes are not JSON
    assert calls("I will call get_weather") is None
    assert calls("[1, 2]") is None             # a list, but not of call objects


def test_exact_match_ignores_call_order():
    gold = [{"name": "a", "arguments": {}}, {"name": "b", "arguments": {}}]
    assert ea["main_error"](list(reversed(gold)), gold) is None


def test_main_error_types():
    main_error = ea["main_error"]
    assert main_error(None, GOLD) == "invalid_format"
    assert main_error(GOLD + GOLD, GOLD) == "extra_call"
    assert main_error([], GOLD) == "missed_call"
    assert main_error([{"name": "get_news", "arguments": {"city": "Paris", "days": 3}}], GOLD) == "wrong_tool"
    assert main_error([{"name": "get_weather", "arguments": {"city": "Paris"}}], GOLD) == "missing_arg"
    assert main_error([{"name": "get_weather", "arguments": {"city": "Paris", "days": 3, "unit": "C"}}], GOLD) == "extra_arg"
    assert main_error([{"name": "get_weather", "arguments": {"city": "Paris", "days": "3"}}], GOLD) == "wrong_type"
    assert main_error([{"name": "get_weather", "arguments": {"city": "London", "days": 3}}], GOLD) == "wrong_value"


def test_precision_recall_f1():
    p, r, f1 = ea["prf"](hits=1, n_pred=2, n_gold=1)
    assert (p, r) == (0.5, 1.0)
    assert abs(f1 - 2 / 3) < 1e-9
    assert ea["prf"](0, 0, 0) == (0.0, 0.0, 0.0)  # no division by zero


def test_analyze_on_a_small_file(tmp_path):
    rows = [
        {"id": 1, "prediction": json.dumps(GOLD), "answer": json.dumps(GOLD)},  # exact
        {"id": 2, "prediction": "not json", "answer": json.dumps(GOLD)},        # invalid
    ]
    path = tmp_path / "preds-test.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    result = ea["analyze"](str(path))
    assert result["n"] == 2
    assert result["valid"] == 0.5
    assert result["exact"] == 0.5
    assert result["errors"]["invalid_format"] == 0.5


def test_score_script_prints_the_metrics(tmp_path):
    rows = [{"id": i, "prediction": json.dumps(GOLD), "answer": json.dumps(GOLD)} for i in range(3)]
    rows.append({"id": 3, "prediction": "[]", "answer": json.dumps(GOLD)})  # valid but wrong
    path = tmp_path / "preds.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = subprocess.run([sys.executable, os.path.join(ROOT, "eval", "score.py"), str(path)],
                         capture_output=True, text=True, check=True).stdout
    assert "Examples:       4" in out
    assert "Valid JSON:     100.0%" in out
    assert "Exact match:    75.0%" in out
