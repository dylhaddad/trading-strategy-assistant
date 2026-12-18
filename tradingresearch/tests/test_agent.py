import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import json

from agent import run_agent
from llm import LLMResponse, ToolCall
from tools import synthetic_prices


class FakeLLM:
    """Returns scripted responses and records what it was shown."""
    def __init__(self, script):
        self.script, self.seen = list(script), []

    def generate(self, system, messages, tools):
        self.seen.append(messages[-1])
        return self.script.pop(0)


def loader(ticker, start, end):
    return synthetic_prices(1500)


def test_happy_path():
    llm = FakeLLM([
        LLMResponse("", [ToolCall("t1", "run_backtest",
                                  {"ticker": "SPY", "strategy": {"kind": "rsi_mean_reversion"}})]),
        LLMResponse("Done: see results.", []),
    ])
    assert run_agent("test rsi on spy", llm, loader) == "Done: see results."
    result = llm.seen[1]["content"][0]
    assert result["is_error"] is False
    out = json.loads(result["content"])
    assert "in_sample" in out and "out_of_sample" in out
    assert "warnings" in out["in_sample"]


def test_invalid_spec_is_returned_to_model_then_retried():
    llm = FakeLLM([
        LLMResponse("", [ToolCall("t1", "run_backtest",
                                  {"ticker": "SPY", "strategy": {"kind": "rsi_mean_reversion", "rsi_length": 1}})]),
        LLMResponse("", [ToolCall("t2", "run_backtest",
                                  {"ticker": "SPY", "strategy": {"kind": "rsi_mean_reversion", "rsi_length": 14}})]),
        LLMResponse("Fixed.", []),
    ])
    assert run_agent("x", llm, loader) == "Fixed."
    assert llm.seen[1]["content"][0]["is_error"] is True
    assert "Invalid strategy spec" in llm.seen[1]["content"][0]["content"]
    assert llm.seen[2]["content"][0]["is_error"] is False


def test_unknown_tool_and_bad_indicator_do_not_crash():
    llm = FakeLLM([
        LLMResponse("", [ToolCall("t1", "place_trade", {}),
                         ToolCall("t2", "get_indicator_summary", {"ticker": "SPY", "indicator": "ichimoku"})]),
        LLMResponse("Unsupported.", []),
    ])
    assert run_agent("x", llm, loader) == "Unsupported."
    assert all(r["is_error"] for r in llm.seen[1]["content"])


def test_max_steps_guard():
    loop = LLMResponse("", [ToolCall("t", "get_indicator_summary", {"ticker": "SPY", "indicator": "rsi"})])
    llm = FakeLLM([loop] * 10)
    assert "Stopped" in run_agent("x", llm, loader, max_steps=3)


def test_irrelevant_field_is_rejected_and_model_can_retry():
    llm = FakeLLM([
        LLMResponse("", [ToolCall("t1", "run_backtest",
                                  {"ticker": "SPY", "strategy": {"kind": "rsi_mean_reversion", "fast": 20}})]),
        LLMResponse("Retrying.", []),
    ])
    run_agent("x", llm, loader)
    r = llm.seen[1]["content"][0]
    assert r["is_error"] is True and "fast" in r["content"]
