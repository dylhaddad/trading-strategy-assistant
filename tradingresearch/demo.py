"""Demos backtesting functionality

Run: python demo.py            (uses live data via yfinance)
       python demo.py --offline   (uses synthetic data)"""
import json
import sys

from backtest import run_split_backtest
from spec import StrategySpec
from tools import get_prices, latest_signal_summary, synthetic_prices

if __name__ == "__main__":
    df = synthetic_prices() if "--offline" in sys.argv else get_prices("SPY", "2026-01-01", "2026-12-01")

    print("Latest RSI:", json.dumps(latest_signal_summary(df, "rsi", length=14), indent=2))

    # LLM will produce this JSON from a plain-English description.
    spec = StrategySpec.model_validate({"kind": "rsi_mean_reversion", "rsi_buy": 30, "rsi_sell": 70})
    print(json.dumps(run_split_backtest(df, spec), indent=2))
