"""Deterministic tools the LLM will call later. The LLM never computes these itself."""
import numpy as np
import pandas as pd
import pandas_ta as ta
import warnings


def get_prices(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download daily OHLCV data. Returns columns Open, High, Low, Close, Volume."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # yfinance's pandas deprecation noise
        import yfinance as yf  # imported lazily so tests don't need network

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):  # newer yfinance returns multi-level columns
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if df.empty:
        raise ValueError(f"No data returned for {ticker}")
    return df


def synthetic_prices(n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Random-walk OHLCV data for tests and offline demos."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.005, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.005, n))
    idx = pd.bdate_range("2018-01-01", periods=n)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close,
         "Volume": rng.integers(1_000_000, 5_000_000, n)},
        index=idx,
    )


def compute_indicator(df: pd.DataFrame, name: str, **params) -> pd.DataFrame | pd.Series:
    """Compute a supported indicator. Whitelisted so the LLM can't call arbitrary code."""
    close = df["Close"]
    if name == "sma":
        return ta.sma(close, length=params.get("length", 20))
    if name == "ema":
        return ta.ema(close, length=params.get("length", 20))
    if name == "rsi":
        return ta.rsi(close, length=params.get("length", 14))
    if name == "macd":
        return ta.macd(close, fast=params.get("fast", 12),
                       slow=params.get("slow", 26), signal=params.get("signal", 9))
    if name == "bbands":
        return ta.bbands(close, length=params.get("length", 20), std=params.get("std", 2.0))
    raise ValueError(f"Unsupported indicator: {name}")


def latest_signal_summary(df: pd.DataFrame, name: str, **params) -> dict:
    """Structured output the LLM can cite, e.g. the latest RSI value and its zone."""
    ind = compute_indicator(df, name, **params)
    last = ind.iloc[-1]
    out = {"indicator": name, "params": params, "as_of": str(df.index[-1].date())}
    if name == "rsi":
        v = float(last)
        out.update(value=round(v, 2),
                   zone="overbought" if v > 70 else "oversold" if v < 30 else "neutral")
    else:
        out["value"] = last.round(4).to_dict() if hasattr(last, "to_dict") else round(float(last), 4)
    return out
