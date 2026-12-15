"""Tool-calling loop: plain English -> validated StrategySpec -> deterministic backtest -> explanation.

"""
import json
import sys
from datetime import date, timedelta
from dotenv import load_dotenv
load_dotenv(override=True)

from pydantic import ValidationError

from backtest import run_split_backtest
from llm import AnthropicLLM, assistant_message, tool_results_message, user_message
from spec import StrategySpec
from tools import get_prices, latest_signal_summary

SYSTEM_PROMPT = """You are a trading-strategy research assistant for education and analysis.

Rules:
- Never compute indicators or backtest results yourself. Use the tools, and report only
  numbers that appear in tool outputs. Do not invent figures.
- Supported strategies: sma_cross, rsi_mean_reversion, bbands_mean_reversion.
  Supported indicators: sma, ema, rsi, macd, bbands.
  If the user asks for anything else, say it is unsupported and offer the closest supported option.
  Do not silently substitute a different strategy.
- If run_backtest returns a validation error, fix the spec and retry (at most twice).
- Always report in-sample AND out-of-sample results, the number of trades, and any warnings
  from the tool. If there are few trades, say the result is not meaningful.
- Describe what a signal or strategy did historically. Never predict prices or give buy/sell
  advice. This is research material, not financial advice.
- Keep the answer concise: what was tested, key results, caveats."""

TOOLS = [
    {
        "name": "get_indicator_summary",
        "description": "Compute the latest value of a technical indicator for a ticker.",
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "e.g. SPY, AAPL"},
                "indicator": {"type": "string", "enum": ["sma", "ema", "rsi", "macd", "bbands"]},
                "params": {"type": "object",
                           "description": "Optional, e.g. {\"length\": 14} or {\"fast\":12,\"slow\":26,\"signal\":9}"},
            },
            "required": ["ticker", "indicator"],
        },
    },
    {
        "name": "run_backtest",
        "description": ("Backtest a strategy on historical daily data. Returns in-sample (first 70%) "
                        "and out-of-sample (last 30%) metrics, plus warnings. Dates default to the last 10 years."),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "start": {"type": "string", "description": "YYYY-MM-DD (optional)"},
                "end": {"type": "string", "description": "YYYY-MM-DD (optional)"},
                "strategy": StrategySpec.model_json_schema(),
            },
            "required": ["ticker", "strategy"],
        },
    },
]


def _dates(args: dict) -> tuple[str, str]:
    end = args.get("end") or date.today().isoformat()
    start = args.get("start") or (date.today() - timedelta(days=3650)).isoformat()
    return start, end


def execute_tool(name: str, args: dict, price_loader, cache: dict) -> tuple[str, bool]:
    """Run one tool call. Returns (json_string, is_error). Never raises: errors go back to the model."""
    def prices(ticker):
        start, end = _dates(args)
        key = (ticker.upper(), start, end)
        if key not in cache:
            cache[key] = price_loader(ticker.upper(), start, end)
        return cache[key]

    try:
        if name == "get_indicator_summary":
            df = prices(args["ticker"])
            out = latest_signal_summary(df, args["indicator"], **(args.get("params") or {}))
        elif name == "run_backtest":
            spec = StrategySpec.model_validate(args["strategy"])
            out = run_split_backtest(prices(args["ticker"]), spec)
        else:
            return f"Unknown tool: {name}", True
        return json.dumps(out, default=str), False
    except ValidationError as e:
        return "Invalid strategy spec: " + json.dumps(
            e.errors(include_url=False, include_context=False, include_input=False), default=str), True
    except Exception as e:  # bad ticker, unsupported indicator, network error, etc.
        return f"{type(e).__name__}: {e}", True


def run_agent(question: str, llm, price_loader=get_prices, max_steps: int = 6, verbose: bool = False) -> str:
    messages = [user_message(question)]
    cache: dict = {}
    for _ in range(max_steps):
        resp = llm.generate(SYSTEM_PROMPT, messages, TOOLS)
        messages.append(assistant_message(resp))
        if not resp.tool_calls:
            return resp.text
        results = []
        for call in resp.tool_calls:
            content, is_err = execute_tool(call.name, call.input, price_loader, cache)
            if verbose:
                print(f"[tool] {call.name}({json.dumps(call.input)}) -> {'ERROR ' if is_err else ''}{content[:200]}")
            results.append((call, content, is_err))
        messages.append(tool_results_message(results))
    return "Stopped: too many tool-calling steps without a final answer."


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Test an RSI mean reversion strategy on SPY."
    print(run_agent(q, AnthropicLLM(), verbose=True))
